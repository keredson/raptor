#include <algorithm>
#include <array>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include <cJSON.h>
#include "fs2_aip.h"
#include "motor_preview.h"
#include "yolov6_boxes.h"
#include "motor_gate.h"
#include "venus.h"

extern "C" int motion_rvd_request(const char* request, char** response);
extern "C" int motion_overlay_submit(const char* json);

namespace {

using yolov6::Crop;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
using Json = std::unique_ptr<cJSON, decltype(&cJSON_Delete)>;

struct CloseFile {
    void operator()(FILE* stream) const { std::fclose(stream); }
};

constexpr int source_width = 3840;
constexpr int source_height = 2160;
volatile sig_atomic_t interrupted = 0;

void stop(int)
{
    interrupted = 1;
}

long long microseconds(Clock::time_point time = Clock::now())
{
    return std::chrono::duration_cast<std::chrono::microseconds>(time.time_since_epoch()).count();
}

Json object()
{
    return Json(cJSON_CreateObject(), cJSON_Delete);
}

const cJSON* field(const cJSON* value, const char* key)
{
    return cJSON_GetObjectItemCaseSensitive(value, key);
}

double number(const cJSON* value, const char* key)
{
    const auto* member = field(value, key);
    if (!cJSON_IsNumber(member))
        throw std::runtime_error(std::string("missing numeric field ") + key);
    return member->valuedouble;
}

struct MotorWatch {
    motor_gate_t gate;
    explicit MotorWatch(int settle_ms) { motor_gate_init(&gate, settle_ms); }
    ~MotorWatch() { motor_gate_close(&gate); }

    bool suppressed(long long now) { return motor_gate_poll(&gate, now); }
};

struct CapturePath {
    char path[sizeof("/tmp/t120-motion.XXXXXX")] = "/tmp/t120-motion.XXXXXX";

    CapturePath()
    {
        const int fd = mkstemp(path);
        if (fd < 0)
            throw std::runtime_error("could not create a temporary FS2 frame file");
        close(fd);
    }

    ~CapturePath()
    {
        unlink(path);
    }
};

bool capture_fs2(const CapturePath& file, uint8_t* pixels)
{
    auto message = object();
    char request[384];
    if (!cJSON_AddStringToObject(message.get(), "cmd", "save") ||
        !cJSON_AddStringToObject(message.get(), "file", file.path) ||
        !cJSON_AddNumberToObject(message.get(), "framesource", RVD_DETECTION_FS_CHANNEL) ||
        !cJSON_AddStringToObject(message.get(), "format", "raw") ||
        !cJSON_PrintPreallocated(message.get(), request, sizeof(request), false))
        throw std::runtime_error("could not build the FS2 capture request");
    char* response = nullptr;
    const int rc = motion_rvd_request(request, &response);
    std::unique_ptr<char, decltype(&std::free)> response_buffer(response, std::free);
    if (rc < 0 || !response)
        return false;

    const Json reply(cJSON_Parse(response), cJSON_Delete);
    const auto* status = cJSON_GetStringValue(field(reply.get(), "status"));
    if (!status || std::strcmp(status, "ok") != 0) {
        const auto* reason = cJSON_GetStringValue(field(reply.get(), "reason"));
        if (reason && std::strcmp(reason, "raw frame grab failed") == 0)
            return false;
        throw std::runtime_error(std::string("FS2 capture failed: ") + response);
    }
    if (number(reply.get(), "width") != fs2::width || number(reply.get(), "height") != fs2::height ||
        number(reply.get(), "bytes") != fs2::input_bytes)
        throw std::runtime_error("unexpected FS2 snapshot dimensions");

    const std::unique_ptr<FILE, CloseFile> snapshot(std::fopen(file.path, "rb"));
    if (!snapshot || std::fread(pixels, 1, fs2::input_bytes, snapshot.get()) != fs2::input_bytes)
        throw std::runtime_error("could not read the FS2 snapshot");
    return true;
}

struct Head { int stride, boxes, scores; };

std::vector<Head> heads(const std::vector<std::string>& names)
{
    std::vector<Head> result;
    for (int stride : yolov6::strides) {
        const auto suffix = std::to_string(stride) + "_output_last_layer";
        const auto boxes = std::find(names.begin(), names.end(), "boxes" + suffix);
        const auto scores = std::find(names.begin(), names.end(), "scores" + suffix);
        if (boxes == names.end() || scores == names.end())
            throw std::runtime_error("unexpected detector output names");
        result.push_back({stride, static_cast<int>(boxes - names.begin()),
                          static_cast<int>(scores - names.begin())});
    }
    return result;
}

void infer(venus::BaseNet& network, const std::vector<Head>& model_heads, Crop crop,
           std::vector<yolov6::Detection>& candidates)
{
    if (network.run() != 0)
        throw std::runtime_error("detector inference failed");
    const float min_logit = std::log(0.25f / 0.75f);
    for (const auto& head : model_heads) {
        const auto boxes = network.get_output(head.boxes);
        const auto scores = network.get_output(head.scores);
        const int side = yolov6::input_size / head.stride;
        if (!boxes || !scores || boxes->data_type() != venus::DataType::FP32 ||
            scores->data_type() != venus::DataType::FP32 ||
            boxes->shape() != std::vector<int>{1, side, side, 4} ||
            scores->shape() != std::vector<int>{1, side, side, 13} ||
            !boxes->data<float>() || !scores->data<float>())
            throw std::runtime_error("unexpected detector output tensor");
        yolov6::decode_head(boxes->data<float>(), scores->data<float>(), head.stride,
                             crop, min_logit, candidates);
    }
}

std::array<float, 4> scale_box(std::array<float, 4> xyxy, std::array<float, 2> scale)
{
    for (size_t i = 0; i < xyxy.size(); ++i)
        xyxy[i] *= scale[i % 2];
    return xyxy;
}

void add_box(cJSON* detections, const yolov6::Detection& box, std::array<float, 2> scale)
{
    const auto xyxy = scale_box(box.xyxy, scale);
    cJSON* entry = cJSON_CreateObject();
    cJSON_AddStringToObject(entry, "label", yolov6::labels[box.category]);
    cJSON_AddNumberToObject(entry, "score", 1 / (1 + std::exp(-box.logit)));
    cJSON_AddItemToObject(entry, "xyxy", cJSON_CreateFloatArray(xyxy.data(), 4));
    cJSON_AddItemToArray(detections, entry);
}

void publish_overlay(const std::vector<yolov6::Detection>& boxes, std::array<float, 2> scale)
{
    auto message = object();
    cJSON* visible = cJSON_AddArrayToObject(message.get(), "boxes");
    int count = 0;
    for (const auto& box : boxes) {
        // A logit of zero is 50% confidence.
        if (box.logit >= 0) {
            add_box(visible, box, scale);
            if (++count == 3)
                break;
        }
    }
    char packet[1024];
    if (cJSON_PrintPreallocated(message.get(), packet, sizeof(packet), false))
        motion_overlay_submit(packet);
}

struct TrackingPose {
    std::array<int, 2> start;
    std::array<int, 2> last_target;
    std::optional<Clock::time_point> quiet_since;
};

template <typename ViewChanged>
void steer(framing::Tracker& tracker, const framing::Decision& decision,
           const framing::MotorCalibration& calibration, bool& actuate,
           std::optional<TrackingPose>& pose, Clock::time_point captured,
           ViewChanged view_changed)
{
    if (!actuate)
        return;

    const bool following = decision.camera_shift_px != framing::Point{};
    if (pose) {
        if (decision.active_tracks || following)
            pose->quiet_since.reset();
        else if (!pose->quiet_since)
            pose->quiet_since = captured;
    }
    const bool returning = pose && pose->quiet_since && captured - *pose->quiet_since >= 15s;
    if (!following && !returning)
        return;

    t120_motor_status status{};
    if (motion_motor_status(&status) != 0 || status.state != 0 ||
        access(MOTOR_ACTIVE_PATH, F_OK) == 0)
        return;
    const std::array<int, 2> current{status.pan, status.tilt};
    if (pose && current != pose->last_target) {
        // Respect a changed view, for example after a manual move.
        pose.reset();
        if (returning)
            return;
    }
    if (returning && pose->start == current) {
        pose.reset();
        return;
    }
    const auto target = returning ? std::optional{pose->start} :
        framing::motor_target(decision, calibration, status);
    if (!target || *target == current || view_changed())
        return;
    const int result = motion_motor_move(&status, (*target)[0], (*target)[1], calibration.move_speed);
    if (result < 0)
        actuate = false;
    if (result != 1)
        return;
    if (returning) {
        pose.reset();
        tracker.view_changed();
    } else {
        if (!pose)
            pose = TrackingPose{current, *target, std::nullopt};
        else
            pose->last_target = *target;
        tracker.accept_move(decision);
    }
}

void detect_fs2(venus::BaseNet& network, venus::Tensor& input, uint8_t* dma_frame,
                const std::vector<Head>& model_heads,
                int seconds, std::chrono::milliseconds period, bool overlay,
                framing::Tracker* tracker,
                const std::optional<framing::MotorCalibration>& calibration, bool actuate)
{
    constexpr std::array<float, 2> main_scale{
        static_cast<float>(source_width) / fs2::width,
        static_cast<float>(source_height) / fs2::height,
    };
    constexpr std::array<Crop, 2> tiles{{{0, 0, fs2::edge}, {fs2::width - fs2::edge, 0, fs2::edge}}};
    const CapturePath file;
    MotorWatch motor(calibration ? calibration->settle_ms : 0);
    unsigned previous_generation = motor.gate.generation;
    std::optional<std::array<int, 2>> motor_position;
    std::optional<TrackingPose> pose;
    const auto deadline = seconds ? Clock::now() + std::chrono::seconds(seconds) :
        Clock::time_point::max();
    while (!interrupted && Clock::now() < deadline) {
        const auto frame_start = Clock::now();
        const bool paused_at_start = motor.suppressed(microseconds(frame_start));
        const bool camera_moved = previous_generation != motor.gate.generation;
        if (!paused_at_start && tracker && calibration && (camera_moved || !motor_position)) {
            t120_motor_status status{};
            const auto before = motor_position;
            motor_position.reset();
            if (motion_motor_status(&status) == 0 && status.state == 0 &&
                status.pan >= 0 && status.tilt >= 0 &&
                static_cast<unsigned>(status.pan) <= status.pan_max &&
                static_cast<unsigned>(status.tilt) <= status.tilt_max)
                motor_position = std::array<int, 2>{status.pan, status.tilt};
            if (camera_moved && before && motor_position) {
                const framing::Point shift{
                    ((*motor_position)[0] - (*before)[0]) * calibration->pixels_per_step[0],
                    ((*motor_position)[1] - (*before)[1]) * calibration->pixels_per_step[1],
                };
                tracker->compensate_view_shift(shift);
            } else if (camera_moved) {
                tracker->view_changed();
            }
        }
        if (!paused_at_start)
            previous_generation = motor.gate.generation;
        const auto view_changed = [&] {
            return motor.suppressed(microseconds()) || previous_generation != motor.gate.generation;
        };
        if (!capture_fs2(file, dma_frame)) {
            // Keep the model and raw queue open when one frame fails.
            if (pose)
                pose->quiet_since.reset();
            std::this_thread::sleep_until(std::min(deadline, frame_start + period));
            continue;
        }
        const auto capture_time = Clock::now();
        const auto captured = microseconds(capture_time);
        motor.suppressed(captured);
        if (__aie_flushcache_dir(dma_frame, fs2::input_bytes, fs2::dma_to_device) != 0)
            throw std::runtime_error("could not flush the FS2 DMA frame");
        std::array<std::vector<yolov6::Detection>, 2> candidates;
        for (size_t i = 0; i < tiles.size(); ++i) {
            const auto& tile = tiles[i];
            auto* input_pixels = input.mudata<uint8_t>();
            if (!input_pixels)
                throw std::runtime_error("could not map the detector input");
            DdrMapping mapping{};
            get_ddr_memory_info(&mapping);
            const auto source = fs2::physical_address(mapping, dma_frame, fs2::input_bytes);
            const auto dest = fs2::physical_address(mapping, input_pixels, fs2::output_bytes);
            if (!source || !dest ||
                __aie_flushcache_dir(input_pixels, fs2::output_bytes, fs2::dma_bidirectional) != 0)
                throw std::runtime_error("could not prepare the FS2 DMA buffers");
            const auto converted = fs2::convert_tile(source, dest, tile.x);
            if (converted != 0 ||
                __aie_flushcache_dir(input_pixels, fs2::output_bytes, fs2::dma_from_device) != 0)
                throw std::runtime_error("could not convert the FS2 tile with AIP");
            infer(network, model_heads, tile, candidates[i]);
        }
        // Moving frames are useful for the overlay, but would mix camera motion
        // into the subject velocity and could trigger another steering command.
        const bool steering_paused = view_changed() || paused_at_start;
        const auto detections = yolov6::merge_horizontal_tiles(candidates, tiles);
        if (tracker) {
            std::vector<framing::Observation> observations;
            observations.reserve(detections.size());
            for (const auto& box : detections) {
                const auto xyxy = scale_box(box.xyxy, main_scale);
                observations.push_back({xyxy, 1 / (1 + std::exp(-box.logit)), box.category,
                                        box.horizontal_tile_clip});
            }
            if (steering_paused) {
                if (pose)
                    pose->quiet_since.reset();
                tracker->remember_clipped_person(captured, observations);
            } else {
                const auto decision = tracker->update(captured, std::move(observations));
                steer(*tracker, decision, *calibration, actuate, pose, capture_time, view_changed);
            }
        }
        if (overlay) {
            publish_overlay(detections, main_scale);
            motor.suppressed(microseconds());
        }
        std::this_thread::sleep_until(std::min(deadline, frame_start + period));
    }
}

void detect(const char* model, int seconds)
{
    auto capture_period = 200ms;
    const char* overlay_mode = std::getenv("RAPTOR_DETECTION_OSD");
    const bool overlay = overlay_mode && std::strcmp(overlay_mode, "1") == 0;
    if (const char* value = std::getenv("RAPTOR_CAPTURE_PERIOD_MS")) {
        char* end = nullptr;
        long period = std::strtol(value, &end, 10);
        if (end == value || *end || period < 100 || period > 1000)
            throw std::runtime_error("RAPTOR_CAPTURE_PERIOD_MS must be between 100 and 1000");
        capture_period = std::chrono::milliseconds(period);
    }
    const char* calibration_path = std::getenv("RAPTOR_MOTOR_CALIBRATION");
    std::optional<framing::MotorCalibration> calibration;
    if (calibration_path)
        calibration = framing::read_motor_calibration(calibration_path);
    const char* actuation = std::getenv("RAPTOR_ACTUATE_FRAMING");
    bool actuate = actuation && std::strcmp(actuation, "1") == 0;
    if (actuate && !calibration)
        throw std::runtime_error("motor actuation requires a calibration file");
    std::unique_ptr<void, decltype(&venus::nmem_free)> dma_frame(
        venus::nmem_memalign(64, fs2::input_bytes), venus::nmem_free);
    if (!dma_frame)
        throw std::runtime_error("could not allocate the FS2 DMA frame");
    auto network = venus::net_create(venus::DataFormat::NHWC);
    if (!network || network->load_model(model) != 0)
        throw std::runtime_error("could not load detector model");
    auto input = network->get_input(0);
    constexpr int edge = fs2::edge;
    static_assert(edge == yolov6::input_size);
    if (!input || input->shape().size() != 4 || input->shape()[1] != edge ||
        input->shape()[2] != edge)
        throw std::runtime_error("unexpected detector input geometry");
    input->reshape({1, edge, edge, 4});
    if (!input->mudata<uint8_t>())
        throw std::runtime_error("could not map the detector input");
    const auto model_heads = heads(network->get_output_names());
    std::optional<framing::Tracker> tracker;
    if (actuate) {
        framing::Settings settings;
        settings.lookahead_seconds =
            calibration->lookahead_seconds + std::chrono::duration<float>(capture_period).count();
        settings.max_velocity_gap_us = std::max(settings.max_velocity_gap_us,
            std::chrono::duration_cast<std::chrono::microseconds>(capture_period * 2).count());
        tracker.emplace(source_width, source_height, settings);
    }
    detect_fs2(*network, *input, static_cast<uint8_t*>(dma_frame.get()), model_heads,
               seconds, capture_period, overlay,
               tracker ? &*tracker : nullptr, calibration, actuate);
}

}

int main(int argc, char** argv)
{
    char* end = nullptr;
    const bool timed = argc == 3;
    const long seconds = timed ? std::strtol(argv[2], &end, 10) : 0;
    if ((argc != 2 && !timed) || (timed && (*end || seconds < 1 || seconds > 3600))) {
        std::fprintf(stderr, "usage: %s model.bin [seconds]\n", argv[0]);
        return 2;
    }

    cpu_set_t npu_cpu;
    CPU_ZERO(&npu_cpu);
    CPU_SET(0, &npu_cpu);
    if (sched_setaffinity(0, sizeof(npu_cpu), &npu_cpu) != 0 || venus::venus_init(0) != 0) {
        std::fprintf(stderr, "could not initialize the NPU detector\n");
        return 1;
    }
    std::signal(SIGINT, stop);
    std::signal(SIGTERM, stop);
    int status = 0;
    try {
        detect(argv[1], seconds);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        status = 1;
    }
    venus::venus_deinit();
    return status;
}
