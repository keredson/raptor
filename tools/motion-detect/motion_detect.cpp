#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include <cJSON.h>
#include "framing_json.h"
#include "motor_preview.h"
#include "nanodet_boxes.h"
#include "../../rmd/rmd_motor_gate.h"
#include "venus.h"

extern "C" int motion_rvd_request(const char* request, char** response);
extern "C" int motion_overlay_submit(const char* json);
extern "C" {
#include "../../rvd/rvd_crop.h"
}
#include "fs2_aip.h"

namespace {

using nanodet::BoxEncoding;
using nanodet::Crop;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
using Json = std::unique_ptr<cJSON, decltype(&cJSON_Delete)>;

struct CloseFile {
    void operator()(FILE* stream) const { std::fclose(stream); }
};

constexpr int source_width = 3840;
constexpr int source_height = 2160;
constexpr int maximum_crop = 1280;
constexpr size_t image_bytes = nanodet::input_size * nanodet::input_size * 3;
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

void emit(FILE* stream, const Json& event)
{
    std::unique_ptr<char, decltype(&cJSON_free)> line(cJSON_PrintUnformatted(event.get()), cJSON_free);
    if (!line || std::fprintf(stream, "%s\n", line.get()) < 0 || std::fflush(stream) != 0)
        throw std::runtime_error("could not write detection output");
}

Json command(const char* verb, const char* path = nullptr, Crop crop = {}, int channel = 0,
             bool continuous = false)
{
    auto message = object();
    cJSON_AddStringToObject(message.get(), "cmd", verb);
    if (path) {
        cJSON_AddStringToObject(message.get(), "file", path);
        if (std::strcmp(verb, "save") == 0) {
            cJSON_AddNumberToObject(message.get(),
                channel == RVD_DETECTION_FS_CHANNEL ? "framesource" : "channel", channel);
            cJSON_AddStringToObject(message.get(), "format", "raw");
            if (continuous)
                cJSON_AddNumberToObject(message.get(), "raw_reader_pid", getpid());
        } else {
            cJSON_AddNumberToObject(message.get(), "channel", channel);
            cJSON_AddNumberToObject(message.get(), "x", crop.x);
            cJSON_AddNumberToObject(message.get(), "y", crop.y);
            cJSON_AddNumberToObject(message.get(), "edge", crop.edge);
        }
    }

    char request[384];
    char* response = nullptr;
    if (!cJSON_PrintPreallocated(message.get(), request, sizeof(request), false))
        throw std::runtime_error("could not build RVD request");
    const int rc = motion_rvd_request(request, &response);
    std::unique_ptr<char, decltype(&std::free)> response_buffer(response, std::free);
    if (rc < 0 || !response) {
        if (continuous)
            return Json(nullptr, cJSON_Delete);
        throw std::runtime_error(std::string("RVD request failed: ") + verb);
    }
    Json reply(cJSON_Parse(response), cJSON_Delete);
    const auto* status = cJSON_GetStringValue(field(reply.get(), "status"));
    if (!status || std::strcmp(status, "ok") != 0) {
        const auto* reason = cJSON_GetStringValue(field(reply.get(), "reason"));
        if (continuous && reason && std::strcmp(reason, "raw frame grab failed") == 0)
            return Json(nullptr, cJSON_Delete);
        throw std::runtime_error(std::string(verb) + ": " + response);
    }
    return reply;
}

struct Grid {
    int columns, rows;
    long long timestamp;
    std::vector<int> active;
};

Grid read_grid(const cJSON* json)
{
    if (number(json, "width") != 640 || number(json, "height") != 360)
        throw std::runtime_error("expected the 640x360 motion stream");
    const double columns = number(json, "columns"), rows = number(json, "rows");
    const double timestamp = number(json, "timestamp");
    if (!(columns >= 1 && rows >= 1 && columns * rows <= 256 &&
          columns == std::floor(columns) && rows == std::floor(rows)))
        throw std::runtime_error("invalid motion grid dimensions");
    if (!(timestamp >= 0 && timestamp < 0x1p53))
        throw std::runtime_error("invalid motion grid timestamp");
    Grid grid{static_cast<int>(columns), static_cast<int>(rows), static_cast<long long>(timestamp), {}};
    const auto* array = field(json, "active_cells");
    if (!cJSON_IsArray(array))
        throw std::runtime_error("invalid active motion cells");
    for (const cJSON* item = array->child; item; item = item->next) {
        if (!cJSON_IsNumber(item) || item->valuedouble != item->valueint ||
            item->valueint < 0 || item->valueint >= grid.columns * grid.rows)
            throw std::runtime_error("motion cell is outside the grid");
        grid.active.push_back(item->valueint);
    }
    return grid;
}

struct Bounds {
    int left = source_width, top = source_height, right = 0, bottom = 0;

    void include(int x0, int y0, int x1, int y1)
    {
        left = std::min(left, x0);
        top = std::min(top, y0);
        right = std::max(right, x1);
        bottom = std::max(bottom, y1);
    }

    bool inside(Crop crop) const
    {
        return crop.x <= left && crop.y <= top &&
               crop.x + crop.edge >= right && crop.y + crop.edge >= bottom;
    }
};

std::vector<int> tile_axis(int start, int end, int edge, int limit)
{
    if (end - start <= edge)
        return {std::clamp((start + end - edge) / 2, 0, limit - edge) & ~1};
    const int travel = end - start - edge;
    const int steps = (travel * 4 + edge * 3 - 1) / (edge * 3);
    std::vector<int> positions;
    for (int i = 0; i <= steps; ++i)
        positions.push_back((start + (travel * i + steps / 2) / steps) & ~1);
    return positions;
}

struct Plan {
    Bounds active;
    std::vector<Crop> crops;
};

// Same 4-connected components, scene margin and overlapping tiles as motion_crops.py.
Plan plan_grid(const Grid& grid, int width, int height, int max_crop)
{
    Plan plan;
    const int columns = grid.columns;
    const int total = columns * grid.rows;
    const int cell_width = (640 / columns) * (width / 640);
    const int cell_height = (360 / grid.rows) * (height / 360);
    std::vector<bool> remaining(total);
    for (int cell : grid.active)
        remaining[cell] = true;

    for (int first = 0; first < total; ++first) {
        if (!remaining[first])
            continue;
        Bounds bounds;
        std::vector<int> group{first};
        remaining[first] = false;
        for (size_t i = 0; i < group.size(); ++i) {
            const int cell = group[i];
            const int col = cell % columns, row = cell / columns;
            bounds.include(col * cell_width, row * cell_height,
                           (col + 1) * cell_width, (row + 1) * cell_height);
            for (int neighbor : {col > 0 ? cell - 1 : -1,
                                 col + 1 < columns ? cell + 1 : -1,
                                 cell - columns, cell + columns}) {
                if (neighbor >= 0 && neighbor < total && remaining[neighbor]) {
                    remaining[neighbor] = false;
                    group.push_back(neighbor);
                }
            }
        }
        plan.active.include(bounds.left, bounds.top, bounds.right, bounds.bottom);
        const int margin = (std::max(bounds.right - bounds.left, bounds.bottom - bounds.top) + 7) / 8;
        const int x0 = std::max(0, (bounds.left - margin) & ~1);
        const int y0 = std::max(0, (bounds.top - margin) & ~1);
        const int x1 = std::min(width, (bounds.right + margin + 1) & ~1);
        const int y1 = std::min(height, (bounds.bottom + margin + 1) & ~1);
        const int edge = std::min(max_crop, std::max(x1 - x0, y1 - y0));
        const auto columns_in_crop = tile_axis(x0, x1, edge, width);
        for (int y : tile_axis(y0, y1, edge, height)) {
            for (int x : columns_in_crop) {
                Crop crop{x, y, edge};
                if (std::find(plan.crops.begin(), plan.crops.end(), crop) == plan.crops.end())
                    plan.crops.push_back(crop);
            }
        }
    }
    return plan;
}

struct Sample {
    Crop crop;
    long long event_started, motion, requested, ready, frame_timestamp;
    unsigned motor_generation = 0;
};

struct Mailbox {
    std::mutex mutex;
    std::condition_variable available;
    std::vector<uint8_t> bytes = std::vector<uint8_t>(image_bytes);
    std::optional<Sample> pending;
    std::exception_ptr producer_error;
    std::atomic<bool> cancelled{false};
    std::atomic<unsigned> motor_generation{0};
    bool finished = false;
    unsigned replaced = 0, grid_updates = 0, active_updates = 0, captured = 0;
    unsigned motor_suppressed_polls = 0;
};

struct MotorWatch {
    rmd_motor_gate_t gate;
    explicit MotorWatch(int settle_ms) { rmd_motor_gate_init(&gate, settle_ms); }
    ~MotorWatch() { rmd_motor_gate_close(&gate); }

    bool suppressed(long long now) { return rmd_motor_gate_poll(&gate, now); }

    bool suppressed(Mailbox& exchange, long long now)
    {
        const bool paused = suppressed(now);
        if (gate.generation != exchange.motor_generation)
            exchange.motor_generation = gate.generation;
        return paused;
    }
};

struct CapturePath {
    char path[sizeof("/tmp/t120-motion.XXXXXX")] = "/tmp/t120-motion.XXXXXX";

    CapturePath()
    {
        const int fd = mkstemp(path);
        if (fd < 0)
            throw std::runtime_error("could not create temporary crop file");
        close(fd);
    }

    ~CapturePath()
    {
        unlink(path);
    }
};

void capture(Mailbox& exchange, const char* file, Sample sample, MotorWatch& watch,
             int channel, int width, int height)
{
    sample.requested = microseconds();
    const auto result = command("save-detect-crop", file, sample.crop, channel);
    if (number(result.get(), "source_width") != width ||
        number(result.get(), "source_height") != height)
        throw std::runtime_error("unexpected capture dimensions");
    sample.frame_timestamp = number(result.get(), "timestamp");
    std::unique_ptr<FILE, CloseFile> pixels(std::fopen(file, "rb"));
    if (!pixels)
        throw std::runtime_error("could not read the captured crop");

    if (watch.suppressed(exchange, microseconds()) ||
        sample.motor_generation != exchange.motor_generation)
        return;
    std::lock_guard<std::mutex> lock(exchange.mutex);
    if (std::fread(exchange.bytes.data(), 1, image_bytes, pixels.get()) != image_bytes)
        throw std::runtime_error("incomplete captured crop");
    sample.ready = microseconds();
    exchange.replaced += exchange.pending.has_value();
    exchange.pending = sample;
    ++exchange.captured;
    exchange.available.notify_one();
}

void produce(Mailbox& exchange, const cpu_set_t& cpu_mask, int seconds, const char* replay_path,
             int motor_settle_ms, std::chrono::milliseconds capture_period, int channel)
{
    try {
        if (sched_setaffinity(0, sizeof(cpu_mask), &cpu_mask) != 0)
            throw std::runtime_error("could not set capture thread affinity");
        const CapturePath file;
        std::ifstream replay;
        if (replay_path) {
            replay.open(replay_path);
            if (!replay)
                throw std::runtime_error("could not open motion replay");
        }

        const auto deadline = Clock::now() + std::chrono::seconds(seconds);
        const int width = channel == 0 ? source_width : 640;
        const int height = channel == 0 ? source_height : 360;
        const int max_crop = channel == 0 ? maximum_crop : nanodet::input_size;
        auto next_grid = Clock::now();
        auto next_capture = next_grid;
        long long last_sample = 0, last_motion = 0, event_started = 0;
        Plan plan;
        std::optional<Crop> current;
        size_t cursor = 0;
        MotorWatch watch(motor_settle_ms);
        while (!interrupted && !exchange.cancelled && Clock::now() < deadline) {
            const auto started = Clock::now();
            if (watch.suppressed(exchange, microseconds(started))) {
                ++exchange.motor_suppressed_polls;
                plan.crops.clear();
                current.reset();
                cursor = 0;
                std::this_thread::sleep_until(std::min(deadline, started + 100ms));
                continue;
            }
            std::optional<Grid> grid;
            if (!replay_path) {
                const auto reply = command("ivs-motion-grid");
                grid = read_grid(reply.get());
            } else if (started >= next_grid) {
                std::string line;
                if (std::getline(replay, line)) {
                    Json reply(cJSON_Parse(line.c_str()), cJSON_Delete);
                    grid = read_grid(reply.get());
                    grid->timestamp = microseconds();
                }
                next_grid = started + 500ms;
            }

            if (grid && grid->timestamp > last_sample && grid->timestamp >= watch.gate.blocked_until) {
                last_sample = grid->timestamp;
                ++exchange.grid_updates;
                if (!grid->active.empty()) {
                    if (last_sample - last_motion > 1000000 || !event_started)
                        event_started = last_sample;
                    last_motion = last_sample;
                    ++exchange.active_updates;
                    plan = plan_grid(*grid, width, height, max_crop);
                }
            }

            if (plan.crops.empty() || microseconds() - last_motion > 1000000) {
                current.reset();
                cursor = 0;
            } else if (started >= next_capture) {
                if (!(current && plan.crops.size() == 1 && plan.active.inside(*current)))
                    current = plan.crops[cursor++ % plan.crops.size()];
                capture(exchange, file.path, {*current, event_started, last_motion, 0, 0, 0,
                                              watch.gate.generation}, watch, channel, width, height);
                next_capture = started + capture_period;
            }
            std::this_thread::sleep_until(std::min(deadline, started + 100ms));
        }
    } catch (...) {
        exchange.producer_error = std::current_exception();
    }
    std::lock_guard<std::mutex> lock(exchange.mutex);
    exchange.finished = true;
    exchange.available.notify_one();
}

void pack_input(uint8_t* input, const uint8_t* bgr, BoxEncoding encoding)
{
    const bool rgb = encoding == BoxEncoding::yolov6n;
    for (size_t pixel = 0; pixel < image_bytes / 3; ++pixel) {
        const auto* color = bgr + 3 * pixel;
        auto* packed = input + 4 * pixel;
        packed[0] = color[rgb ? 2 : 0];
        packed[1] = color[1];
        packed[2] = color[rgb ? 0 : 2];
        packed[3] = 0;
    }
}

std::optional<Sample> next_sample(Mailbox& exchange, uint8_t* input, BoxEncoding encoding)
{
    std::unique_lock<std::mutex> lock(exchange.mutex);
    exchange.available.wait(lock, [&] { return exchange.pending || exchange.finished; });
    if (!exchange.pending)
        return std::nullopt;
    pack_input(input, exchange.bytes.data(), encoding);
    const auto sample = exchange.pending;
    exchange.pending.reset();
    return sample;
}

struct Head { int stride, boxes, scores; };

std::vector<Head> heads(const std::vector<std::string>& names, BoxEncoding encoding)
{
    std::vector<Head> result;
    for (int stride : nanodet::strides) {
        if (encoding == BoxEncoding::yolov6n && stride == 64)
            break;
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

struct InferenceTiming {
    long long started, finished;
};

InferenceTiming infer(venus::BaseNet& network, const std::vector<Head>& model_heads, Crop crop,
                      std::vector<nanodet::Detection>& candidates, BoxEncoding encoding)
{
    const auto start = microseconds();
    if (network.run() != 0)
        throw std::runtime_error("detector inference failed");
    const auto finish = microseconds();
    const float min_logit = std::log(0.25f / 0.75f);
    for (const auto& head : model_heads) {
        const auto boxes = network.get_output(head.boxes);
        const auto scores = network.get_output(head.scores);
        const int side = nanodet::input_size / head.stride;
        if (!boxes || !scores || boxes->data_type() != venus::DataType::FP32 ||
            scores->data_type() != venus::DataType::FP32 ||
            boxes->shape() != std::vector<int>{1, side, side, nanodet::regression_channels(encoding)} ||
            scores->shape() != std::vector<int>{1, side, side, 13} ||
            !boxes->data<float>() || !scores->data<float>())
            throw std::runtime_error("unexpected detector output tensor");
        nanodet::decode_head(boxes->data<float>(), scores->data<float>(), head.stride,
                             crop, min_logit, candidates, encoding);
    }
    return {start, finish};
}

std::array<float, 4> scale_box(std::array<float, 4> xyxy, framing::Point scale)
{
    for (size_t i = 0; i < xyxy.size(); ++i)
        xyxy[i] *= scale[i % 2];
    return xyxy;
}

void add_box(cJSON* detections, const nanodet::Detection& box, framing::Point scale)
{
    const auto xyxy = scale_box(box.xyxy, scale);
    cJSON* entry = cJSON_CreateObject();
    cJSON_AddStringToObject(entry, "label", nanodet::labels[box.category]);
    cJSON_AddNumberToObject(entry, "score", 1 / (1 + std::exp(-box.logit)));
    cJSON_AddItemToObject(entry, "xyxy", cJSON_CreateFloatArray(xyxy.data(), 4));
    cJSON_AddItemToArray(detections, entry);
}

void add_boxes(cJSON* event, const std::vector<nanodet::Detection>& boxes)
{
    cJSON* detections = cJSON_AddArrayToObject(event, "boxes");
    for (const auto& box : boxes)
        add_box(detections, box, {1, 1});
}

int publish_overlay(const std::vector<nanodet::Detection>& boxes, framing::Point scale)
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
    if (!cJSON_PrintPreallocated(message.get(), packet, sizeof(packet), false) ||
        motion_overlay_submit(packet) != 0)
        return -1;
    return count;
}

template <typename ViewChanged>
bool consider_motor_move(cJSON* row, const framing::Decision& decision,
                         const framing::MotorCalibration& calibration, bool& actuate,
                         ViewChanged view_changed)
{
    if (!decision.camera_shift_px[0] && !decision.camera_shift_px[1])
        return false;
    t120_motor_status status{};
    const bool valid = motion_motor_status(&status) == 0;
    if (valid && access(RMD_MOTOR_ACTIVE_PATH, F_OK) == 0)
        status.state = 1;
    const auto target = framing::append_motor_target(row, decision, calibration,
                                                      valid ? &status : nullptr);
    if (!actuate || !target || view_changed() ||
        ((*target)[0] == status.pan && (*target)[1] == status.tilt))
        return false;
    const auto sent = microseconds();
    const int result = motion_motor_move(&status, (*target)[0], (*target)[1], calibration.move_speed);
    cJSON_AddNumberToObject(row, "motor_request_speed", calibration.move_speed);
    cJSON_AddNumberToObject(row, "motor_request_us", sent);
    cJSON_AddNumberToObject(row, "motor_reply_us", microseconds());
    cJSON_AddStringToObject(row, "motor_command",
        result == 1 ? "accepted" : result == 0 ? "rejected" : "unconfirmed");
    if (result < 0)
        actuate = false;
    return result == 1;
}

void detect_tile_pairs(venus::BaseNet& network, venus::Tensor& input, uint8_t* dma_frame,
                       const std::vector<Head>& model_heads, BoxEncoding encoding,
                       FILE* events, int seconds, std::chrono::milliseconds period, bool overlay,
                       framing::Tracker* tracker,
                       const std::optional<framing::MotorCalibration>& calibration, bool actuate)
{
    const bool hardware = dma_frame != nullptr;
    const int width = hardware ? fs2::width : 640;
    const int height = hardware ? fs2::height : 360;
    const int channel = hardware ? RVD_DETECTION_FS_CHANNEL : 1;
    const size_t frame_bytes = width * height * 3 / 2;
    const framing::Point main_scale{
        static_cast<float>(source_width) / width, static_cast<float>(source_height) / height};
    const std::array<Crop, 2> tiles{{{0, 0, height}, {width - height, 0, height}}};
    const CapturePath file;
    std::vector<uint8_t> frame(hardware ? 0 : frame_bytes);
    std::vector<uint8_t> bgr(hardware ? 0 : image_bytes);
    auto* pixels = hardware ? dma_frame : frame.data();
    MotorWatch motor(calibration ? calibration->settle_ms : 0);
    unsigned previous_generation = motor.gate.generation;
    std::optional<std::array<int, 2>> motor_position;
    unsigned accepted_moves = 0, steering_paused_pairs = 0;

    auto ready = object();
    cJSON_AddStringToObject(ready.get(), "type", "ready");
    cJSON_AddStringToObject(ready.get(), "mode", hardware ? "fs2-two-tiles" : "fs1-two-tiles");
    cJSON_AddStringToObject(ready.get(), "model", encoding == BoxEncoding::yolov6n ? "yolov6n" : "nanodet");
    cJSON_AddNumberToObject(ready.get(), "capture_stream", channel);
    cJSON_AddNumberToObject(ready.get(), "width", width);
    cJSON_AddNumberToObject(ready.get(), "height", height);
    cJSON_AddNumberToObject(ready.get(), "capture_period_ms", period.count());
    cJSON_AddNumberToObject(ready.get(), "seconds", seconds);
    cJSON_AddBoolToObject(ready.get(), "overlay", overlay);
    cJSON_AddBoolToObject(ready.get(), "motor_actuation", actuate);
    emit(events, ready);

    const auto started = Clock::now();
    const auto deadline = started + std::chrono::seconds(seconds);
    unsigned pairs = 0, missed_captures = 0;
    while (!interrupted && Clock::now() < deadline) {
        const auto frame_start = Clock::now();
        const bool paused_at_start = motor.suppressed(microseconds(frame_start));
        const bool camera_moved = previous_generation != motor.gate.generation;
        std::optional<framing::Point> camera_shift;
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
                if (tracker->compensate_view_shift(shift))
                    camera_shift = shift;
            } else if (camera_moved) {
                tracker->view_changed();
            }
        }
        if (!paused_at_start)
            previous_generation = motor.gate.generation;
        const auto view_changed = [&] {
            return motor.suppressed(microseconds()) || previous_generation != motor.gate.generation;
        };
        const auto result = command("save", file.path, {}, channel, true);
        if (!result) {
            // Keep the model and raw queue open when one frame fails.
            ++missed_captures;
            auto event = object();
            cJSON_AddStringToObject(event.get(), "type", "capture_missed");
            cJSON_AddNumberToObject(event.get(), "timestamp_us", microseconds());
            cJSON_AddNumberToObject(event.get(), "wait_us", microseconds() - microseconds(frame_start));
            emit(events, event);
            std::this_thread::sleep_until(std::min(deadline, frame_start + period));
            continue;
        }
        if (number(result.get(), "width") != width || number(result.get(), "height") != height ||
            number(result.get(), "bytes") != frame_bytes)
            throw std::runtime_error("unexpected detector snapshot dimensions");
        {
            std::unique_ptr<FILE, CloseFile> snapshot(std::fopen(file.path, "rb"));
            if (!snapshot || std::fread(pixels, 1, frame_bytes, snapshot.get()) != frame_bytes)
                throw std::runtime_error("could not read the detector snapshot");
        }
        const auto captured = microseconds();
        motor.suppressed(captured);
        const bool motor_active_at_capture = motor.gate.active;
        long long preprocess_us = 0, aip_us = 0, npu_us = 0;
        if (hardware) {
            const auto prep_start = microseconds();
            if (__aie_flushcache_dir(dma_frame, fs2::input_bytes, fs2::dma_to_device) != 0)
                throw std::runtime_error("could not flush the FS2 DMA frame");
            preprocess_us += microseconds() - prep_start;
        }
        std::array<std::vector<nanodet::Detection>, 2> candidates;
        for (size_t i = 0; i < tiles.size(); ++i) {
            const auto& tile = tiles[i];
            const auto prep_start = microseconds();
            auto* input_pixels = input.mudata<uint8_t>();
            if (!input_pixels)
                throw std::runtime_error("could not map the detector input");
            if (hardware) {
                DdrMapping mapping{};
                get_ddr_memory_info(&mapping);
                const auto source = fs2::physical_address(mapping, dma_frame, fs2::input_bytes);
                const auto dest = fs2::physical_address(mapping, input_pixels, fs2::output_bytes);
                if (!source || !dest ||
                    __aie_flushcache_dir(input_pixels, fs2::output_bytes, fs2::dma_bidirectional) != 0)
                    throw std::runtime_error("could not prepare the FS2 DMA buffers");
                const auto aip_start = microseconds();
                const auto converted = fs2::convert_tile(source, dest, tile.x,
                                                         encoding == BoxEncoding::yolov6n);
                aip_us += microseconds() - aip_start;
                if (converted != 0 ||
                    __aie_flushcache_dir(input_pixels, fs2::output_bytes, fs2::dma_from_device) != 0)
                    throw std::runtime_error("could not convert the FS2 tile with AIP");
            } else {
                if (rvd_crop_nv12_to_bgr(pixels, frame_bytes, width, height,
                                         tile.x, tile.y, tile.edge, bgr.data()) != 0)
                    throw std::runtime_error("could not convert the FS1 tile");
                pack_input(input_pixels, bgr.data(), encoding);
            }
            preprocess_us += microseconds() - prep_start;
            const auto timing = infer(network, model_heads, tile, candidates[i], encoding);
            npu_us += timing.finished - timing.started;
        }
        ++pairs;
        // Moving frames are useful for the overlay, but would mix camera motion
        // into the subject velocity and could trigger another steering command.
        const bool steering_paused = view_changed() || paused_at_start;
        steering_paused_pairs += steering_paused;
        const auto detections = nanodet::merge_horizontal_tiles(candidates, tiles);
        auto event = object();
        cJSON_AddStringToObject(event.get(), "type", "tile_pair");
        cJSON_AddNumberToObject(event.get(), "pair", pairs);
        cJSON_AddNumberToObject(event.get(), "captured_us", captured);
        cJSON_AddNumberToObject(event.get(), "capture_us", captured - microseconds(frame_start));
        cJSON_AddNumberToObject(event.get(), "preprocess_us", preprocess_us);
        if (hardware)
            cJSON_AddNumberToObject(event.get(), "aip_us", aip_us);
        cJSON_AddNumberToObject(event.get(), "npu_us", npu_us);
        cJSON_AddNumberToObject(event.get(), "boxes_ready_us", microseconds());
        cJSON_AddBoolToObject(event.get(), "motor_active_at_capture", motor_active_at_capture);
        cJSON_AddBoolToObject(event.get(), "steering_paused", steering_paused);
        if (camera_shift)
            cJSON_AddItemToObject(event.get(), "camera_shift_since_capture_px",
                                  cJSON_CreateFloatArray(camera_shift->data(), camera_shift->size()));
        add_boxes(event.get(), detections);
        bool moved = false;
        if (tracker) {
            std::vector<framing::Observation> observations;
            observations.reserve(detections.size());
            for (const auto& box : detections) {
                const auto xyxy = scale_box(box.xyxy, main_scale);
                observations.push_back({xyxy, 1 / (1 + std::exp(-box.logit)), box.category,
                                        box.horizontal_tile_clip});
            }
            if (steering_paused) {
                tracker->remember_clipped_person(captured, observations);
            } else {
                const auto decision = tracker->update(captured, {}, std::move(observations));
                auto* row = framing::decision_row(captured, decision);
                cJSON_AddItemToObject(event.get(), "framing", row);
                if (calibration)
                    moved = consider_motor_move(row, decision, *calibration, actuate, view_changed);
                if (moved) {
                    tracker->accept_move(decision);
                    ++accepted_moves;
                }
            }
        }
        if (overlay) {
            const int visible = publish_overlay(detections, main_scale);
            const auto submitted = microseconds();
            motor.suppressed(submitted);
            cJSON_AddNumberToObject(event.get(), "overlay_boxes", visible);
            if (visible >= 0)
                cJSON_AddNumberToObject(event.get(), "overlay_submitted_us", submitted);
            cJSON_AddBoolToObject(event.get(), "motor_active_at_overlay", motor.gate.active);
        }
        emit(events, event);
        std::this_thread::sleep_until(std::min(deadline, frame_start + period));
    }

    auto summary = object();
    cJSON_AddStringToObject(summary.get(), "type", "summary");
    cJSON_AddNumberToObject(summary.get(), "pairs", pairs);
    cJSON_AddNumberToObject(summary.get(), "inferences", tiles.size() * pairs);
    cJSON_AddNumberToObject(summary.get(), "missed_captures", missed_captures);
    cJSON_AddNumberToObject(summary.get(), "elapsed_ms", (microseconds() - microseconds(started)) / 1000.0);
    cJSON_AddNumberToObject(summary.get(), "npu_pool_bytes", venus::venus_get_used_mem_size());
    if (calibration) {
        cJSON_AddNumberToObject(summary.get(), "steering_paused_pairs", steering_paused_pairs);
        cJSON_AddNumberToObject(summary.get(), "accepted_moves", accepted_moves);
    }
    emit(events, summary);
}

void emit_detection(FILE* events, const Sample& sample, const std::vector<nanodet::Detection>& boxes,
                    long long npu_start, long long npu_finished, bool overlay)
{
    auto event = object();
    cJSON_AddStringToObject(event.get(), "type", "detections");
    cJSON_AddNumberToObject(event.get(), "event_started_us", sample.event_started);
    cJSON_AddNumberToObject(event.get(), "motion_us", sample.motion);
    cJSON_AddNumberToObject(event.get(), "request_us", sample.requested);
    cJSON_AddNumberToObject(event.get(), "crop_ready_us", sample.ready);
    cJSON_AddNumberToObject(event.get(), "frame_timestamp_us", sample.frame_timestamp);
    cJSON_AddNumberToObject(event.get(), "npu_started_us", npu_start);
    cJSON_AddNumberToObject(event.get(), "npu_finished_us", npu_finished);
    cJSON_AddNumberToObject(event.get(), "boxes_ready_us", microseconds());
    const int coords[] = {sample.crop.x, sample.crop.y, sample.crop.edge};
    cJSON_AddItemToObject(event.get(), "crop_xye", cJSON_CreateIntArray(coords, 3));
    add_boxes(event.get(), boxes);
    emit(events, event);
    if (overlay)
        publish_overlay(boxes, {1, 1});
}

void detect(const char* model, FILE* events, int seconds, const char* replay, const cpu_set_t& cpu_mask)
{
    const char* family = std::getenv("RAPTOR_MODEL_FAMILY");
    const auto encoding = family && std::strcmp(family, "yolov6n") == 0
        ? BoxEncoding::yolov6n : BoxEncoding::nanodet;
    if (family && encoding == BoxEncoding::nanodet && std::strcmp(family, "nanodet") != 0)
        throw std::runtime_error("RAPTOR_MODEL_FAMILY must be nanodet or yolov6n");
    auto capture_period = 100ms;
    const char* capture_stream = std::getenv("RAPTOR_CAPTURE_STREAM");
    const bool hardware = capture_stream && std::strcmp(capture_stream, "2") == 0;
    const int channel = capture_stream && std::strcmp(capture_stream, "1") == 0 ? 1 : 0;
    const int main_scale = channel == 0 ? 1 : 6;
    const char* tile_mode = std::getenv("RAPTOR_FS1_TWO_TILES");
    const bool tile_pairs = hardware || (tile_mode && std::strcmp(tile_mode, "1") == 0);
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
    if (actuate && (!calibration || replay))
        throw std::runtime_error("motor actuation requires live capture and a calibration file");
    std::unique_ptr<void, decltype(&venus::nmem_free)> dma_frame(
        hardware ? venus::nmem_memalign(64, fs2::input_bytes) : nullptr, venus::nmem_free);
    if (hardware && !dma_frame)
        throw std::runtime_error("could not allocate the FS2 DMA frame");
    auto network = venus::net_create(venus::DataFormat::NHWC);
    if (!network || network->load_model(model) != 0)
        throw std::runtime_error("could not load detector model");
    auto input = network->get_input(0);
    constexpr int edge = nanodet::input_size;
    if (!input || input->shape().size() != 4 || input->shape()[1] != edge ||
        input->shape()[2] != edge)
        throw std::runtime_error("unexpected detector input geometry");
    input->reshape({1, edge, edge, 4});
    auto* bytes = input->mudata<uint8_t>();
    if (!bytes)
        throw std::runtime_error("could not map the detector input");
    const auto model_heads = heads(network->get_output_names(), encoding);
    const char* framing_mode = std::getenv("RAPTOR_LOG_FRAMING");
    std::optional<framing::Tracker> tracker;
    if (calibration || (framing_mode && std::strcmp(framing_mode, "1") == 0)) {
        framing::Settings settings;
        const char* center_tracks = std::getenv("RAPTOR_CENTER_TRACKS");
        if (center_tracks && std::strcmp(center_tracks, "0") == 0)
            settings.center_delay_us = 0;
        if (calibration)
            settings.lookahead_seconds = calibration->lookahead_seconds;
        if (tile_pairs) {
            settings.lookahead_seconds += std::chrono::duration<float>(capture_period).count();
            settings.max_velocity_gap_us = std::max(settings.max_velocity_gap_us,
                std::chrono::duration_cast<std::chrono::microseconds>(capture_period * 2).count());
        }
        tracker.emplace(source_width, source_height, settings);
    }
    if (tile_pairs) {
        if (replay)
            throw std::runtime_error("the tile-pair tracker requires live capture");
        detect_tile_pairs(*network, *input, static_cast<uint8_t*>(dma_frame.get()), model_heads,
                          encoding, events, seconds, capture_period, overlay,
                          tracker ? &*tracker : nullptr, calibration, actuate);
        return;
    }

    auto ready = object();
    cJSON_AddStringToObject(ready.get(), "type", "ready");
    cJSON_AddStringToObject(ready.get(), "model", encoding == BoxEncoding::yolov6n ? "yolov6n" : "nanodet");
    cJSON_AddStringToObject(ready.get(), "motion_source", replay ? "replay" : "live");
    cJSON_AddNumberToObject(ready.get(), "seconds", seconds);
    cJSON_AddNumberToObject(ready.get(), "capture_period_ms", capture_period.count());
    cJSON_AddNumberToObject(ready.get(), "capture_stream", channel);
    if (tracker)
        cJSON_AddBoolToObject(ready.get(), "framing_log", true);
    if (calibration)
        cJSON_AddBoolToObject(ready.get(), "motor_preview", true);
    if (actuate)
        cJSON_AddBoolToObject(ready.get(), "motor_actuation", true);
    emit(events, ready);

    Mailbox exchange;
    std::thread producer(produce, std::ref(exchange), std::cref(cpu_mask), seconds, replay,
                         calibration ? calibration->settle_ms : 0, capture_period, channel);
    unsigned inferences = 0;
    unsigned motor_generation = 0, discarded_for_motor = 0;
    unsigned accepted_moves = 0;
    const auto view_changed = [&](const Sample& sample) {
        return sample.motor_generation != exchange.motor_generation ||
               (calibration && access(RMD_MOTOR_ACTIVE_PATH, F_OK) == 0);
    };
    try {
        while (auto sample = next_sample(exchange, bytes, encoding)) {
            if (view_changed(*sample)) {
                ++discarded_for_motor;
                continue;
            }
            std::vector<nanodet::Detection> candidates;
            const auto timing = infer(*network, model_heads, sample->crop, candidates, encoding);
            auto detections = nanodet::suppress_overlaps(candidates);
            if (view_changed(*sample)) {
                ++discarded_for_motor;
                continue;
            }
            sample->crop.x *= main_scale;
            sample->crop.y *= main_scale;
            sample->crop.edge *= main_scale;
            for (auto& box : detections)
                for (float& position : box.xyxy)
                    position *= main_scale;
            emit_detection(events, *sample, detections, timing.started, timing.finished, overlay);
            if (tracker) {
                if (sample->motor_generation != motor_generation) {
                    tracker->view_changed();
                    motor_generation = sample->motor_generation;
                }
                std::vector<framing::Observation> observations;
                observations.reserve(detections.size());
                for (const auto& box : detections)
                    observations.push_back({box.xyxy, 1 / (1 + std::exp(-box.logit)), box.category});
                const auto decision = tracker->update(sample->frame_timestamp, sample->crop,
                                                      std::move(observations));
                Json row(framing::decision_row(sample->frame_timestamp, decision), cJSON_Delete);
                if (calibration && consider_motor_move(row.get(), decision, *calibration,
                        actuate, [&] { return view_changed(*sample); })) {
                    tracker->accept_move(decision);
                    ++accepted_moves;
                }
                emit(events, row);
            }
            ++inferences;
        }
    } catch (...) {
        exchange.cancelled = true;
        producer.join();
        throw;
    }
    producer.join();
    if (exchange.producer_error)
        std::rethrow_exception(exchange.producer_error);

    auto summary = object();
    cJSON_AddStringToObject(summary.get(), "type", "summary");
    cJSON_AddNumberToObject(summary.get(), "grid_updates", exchange.grid_updates);
    cJSON_AddNumberToObject(summary.get(), "active_grid_updates", exchange.active_updates);
    cJSON_AddNumberToObject(summary.get(), "captured", exchange.captured);
    cJSON_AddNumberToObject(summary.get(), "replaced_pending", exchange.replaced);
    cJSON_AddNumberToObject(summary.get(), "inferences", inferences);
    cJSON_AddNumberToObject(summary.get(), "npu_pool_bytes", venus::venus_get_used_mem_size());
    if (calibration) {
        cJSON_AddNumberToObject(summary.get(), "motor_suppressed_polls", exchange.motor_suppressed_polls);
        cJSON_AddNumberToObject(summary.get(), "discarded_for_motor", discarded_for_motor);
        cJSON_AddNumberToObject(summary.get(), "accepted_moves", accepted_moves);
    }
    emit(events, summary);
}

}

int main(int argc, char** argv)
{
    char* end = nullptr;
    const long seconds = argc >= 3 ? std::strtol(argv[2], &end, 10) : 0;
    if (argc < 3 || argc > 4 || !end || *end || seconds < 1 || seconds > 3600) {
        std::fprintf(stderr, "usage: %s model.bin seconds [motion-grid.jsonl] 3>detections.jsonl\n", argv[0]);
        return 2;
    }

    std::unique_ptr<FILE, CloseFile> events(fdopen(3, "w"));
    cpu_set_t allowed;
    cpu_set_t npu_cpu;
    CPU_ZERO(&npu_cpu);
    CPU_SET(0, &npu_cpu);
    if (!events || sched_getaffinity(0, sizeof(allowed), &allowed) != 0 ||
        sched_setaffinity(0, sizeof(npu_cpu), &npu_cpu) != 0 || venus::venus_init(0) != 0) {
        std::fprintf(stderr, "could not initialize the NPU detector\n");
        return 1;
    }
    std::signal(SIGINT, stop);
    std::signal(SIGTERM, stop);
    int status = 0;
    try {
        detect(argv[1], events.get(), seconds, argc == 4 ? argv[3] : nullptr, allowed);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        status = 1;
    }
    venus::venus_deinit();
    return status;
}
