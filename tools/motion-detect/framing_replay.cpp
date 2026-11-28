#include "framing_json.h"
#include "motor_preview.h"

#include <cstdio>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

using Json = std::unique_ptr<cJSON, decltype(&cJSON_Delete)>;

double number(const cJSON* value)
{
    if (!cJSON_IsNumber(value) || !std::isfinite(value->valuedouble))
        throw std::runtime_error("expected a number in detections JSONL");
    return value->valuedouble;
}

std::vector<framing::Observation> read_observations(const cJSON* row)
{
    std::vector<framing::Observation> observations;
    const cJSON* boxes = cJSON_GetObjectItemCaseSensitive(row, "boxes");
    if (!cJSON_IsArray(boxes))
        throw std::runtime_error("expected a boxes array");
    for (const cJSON* entry = boxes->child; entry; entry = entry->next) {
        const char* label = cJSON_GetStringValue(cJSON_GetObjectItemCaseSensitive(entry, "label"));
        if (!label)
            throw std::runtime_error("expected a box label");
        const auto& labels = nanodet::labels;
        const auto category = std::find(labels.begin(), labels.end(), std::string(label));
        if (category == labels.end())
            continue;
        const cJSON* xyxy = cJSON_GetObjectItemCaseSensitive(entry, "xyxy");
        if (!cJSON_IsArray(xyxy) || cJSON_GetArraySize(xyxy) != 4)
            throw std::runtime_error("expected four box coordinates");
        framing::Observation observation{};
        for (int i = 0; i < 4; ++i)
            observation.box[i] = number(cJSON_GetArrayItem(xyxy, i));
        observation.score = number(cJSON_GetObjectItemCaseSensitive(entry, "score"));
        observation.category = category - labels.begin();
        observations.push_back(observation);
    }
    return observations;
}

void replay(std::istream& input, const std::optional<framing::MotorCalibration>& calibration,
            const t120_motor_status& motor)
{
    framing::Settings settings;
    if (calibration)
        settings.lookahead_seconds = calibration->lookahead_seconds;
    framing::Tracker tracker(3840, 2160, settings);
    for (std::string line; std::getline(input, line);) {
        const Json row(cJSON_ParseWithOpts(line.c_str(), nullptr, true), cJSON_Delete);
        if (!row)
            throw std::runtime_error("invalid detections JSONL");
        const auto* type = cJSON_GetStringValue(cJSON_GetObjectItemCaseSensitive(row.get(), "type"));
        if (!type || std::string(type) != "detections")
            continue;
        const double timestamp = number(cJSON_GetObjectItemCaseSensitive(row.get(), "frame_timestamp_us"));
        if (timestamp < 0 || timestamp >= 0x1p53 || timestamp != std::floor(timestamp))
            throw std::runtime_error("invalid frame timestamp");
        const auto* crop = cJSON_GetObjectItemCaseSensitive(row.get(), "crop_xye");
        int xye[3];
        for (int i = 0; i < 3; ++i) {
            const double coordinate = number(cJSON_GetArrayItem(crop, i));
            if (coordinate < 0 || coordinate > 3840 || coordinate != std::floor(coordinate))
                throw std::runtime_error("invalid crop coordinates");
            xye[i] = coordinate;
        }
        if (xye[2] <= 0 || xye[0] + xye[2] > 3840 || xye[1] + xye[2] > 2160)
            throw std::runtime_error("crop is outside the full frame");
        const auto decision = tracker.update(timestamp, {xye[0], xye[1], xye[2]},
                                             read_observations(row.get()));
        const Json output(framing::decision_row(timestamp, decision), cJSON_Delete);
        if (calibration)
            framing::append_motor_target(output.get(), decision, *calibration, &motor);
        const std::unique_ptr<char, decltype(&cJSON_free)> json(cJSON_PrintUnformatted(output.get()),
                                                              cJSON_free);
        if (!json || std::puts(json.get()) == EOF)
            throw std::runtime_error("could not write framing output");
    }
    if (input.bad())
        throw std::runtime_error("could not read detections JSONL");
}

int steps(const char* text)
{
    std::size_t end;
    const long value = std::stol(text, &end);
    if (text[end] || value < 0 || value > INT32_MAX)
        throw std::runtime_error("invalid motor position or limit in steps");
    return value;
}

}

int main(int argc, char** argv)
{
    if (argc != 2 && argc != 7) {
        std::fprintf(stderr, "usage: %s detections.jsonl [calibration.json pan tilt pan-max tilt-max]\n",
                     argv[0]);
        return 2;
    }
    try {
        std::ifstream input(argv[1]);
        if (!input)
            throw std::runtime_error("could not open detections JSONL");
        std::optional<framing::MotorCalibration> calibration;
        t120_motor_status motor{};
        if (argc == 7) {
            calibration = framing::read_motor_calibration(argv[2]);
            motor.pan = steps(argv[3]);
            motor.tilt = steps(argv[4]);
            motor.pan_max = steps(argv[5]);
            motor.tilt_max = steps(argv[6]);
        }
        replay(input, calibration, motor);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
