#ifndef T120_MOTOR_PREVIEW_H
#define T120_MOTOR_PREVIEW_H

#include "framing_json.h"
#include "motor_status.h"

#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>

namespace framing {

struct MotorCalibration {
    Point pixels_per_step;
    std::array<std::optional<int>, 2> max_step_change;
    int settle_ms;
    float lookahead_seconds;
    int move_speed;
};

inline MotorCalibration read_motor_calibration(const char* path)
{
    const auto close_file = [](FILE* stream) { std::fclose(stream); };
    const std::unique_ptr<FILE, decltype(close_file)> file(std::fopen(path, "rb"), close_file);
    char buffer[8192];
    const size_t length = file ? std::fread(buffer, 1, sizeof(buffer) - 1, file.get()) : 0;
    if (!length || !std::feof(file.get()) || std::ferror(file.get()))
        throw std::runtime_error("could not read motor calibration");
    buffer[length] = '\0';
    const std::unique_ptr<cJSON, decltype(&cJSON_Delete)> json(
        cJSON_ParseWithOpts(buffer, nullptr, true), cJSON_Delete);
    const auto* config = cJSON_GetObjectItemCaseSensitive(json.get(), "planner");
    if (!cJSON_IsObject(config))
        throw std::runtime_error("missing motor calibration planner settings");

    const auto number = [](const cJSON* value) {
        if (!cJSON_IsNumber(value) || !std::isfinite(value->valuedouble))
            throw std::runtime_error("invalid number in motor calibration");
        return value->valuedouble;
    };
    MotorCalibration calibration{};
    const auto* scales = cJSON_GetObjectItemCaseSensitive(config, "pixels_per_step");
    const auto* steps = cJSON_GetObjectItemCaseSensitive(config, "max_step_change");
    for (int axis = 0; axis < 2; ++axis) {
        const double scale = number(cJSON_GetArrayItem(scales, axis));
        if (std::abs(scale) < 0.1 || std::abs(scale) > 100)
            throw std::runtime_error("invalid motor calibration scale");
        calibration.pixels_per_step[axis] = scale;
        const auto* step_limit = cJSON_GetArrayItem(steps, axis);
        if (axis == 0 && cJSON_IsNull(step_limit))
            continue;
        const double limit = number(step_limit);
        if (limit < 1 || limit > 1000 || limit != std::floor(limit))
            throw std::runtime_error("invalid motor calibration step limit");
        calibration.max_step_change[axis] = limit;
    }
    const double settle = number(cJSON_GetObjectItemCaseSensitive(config, "settle_ms"));
    const double lookahead = number(cJSON_GetObjectItemCaseSensitive(config, "lookahead_ms"));
    if (settle < 1 || settle > 2000 || settle != std::floor(settle) ||
        lookahead < 1 || lookahead > 2000)
        throw std::runtime_error("invalid motor calibration timing");
    calibration.settle_ms = settle;
    calibration.lookahead_seconds = lookahead / 1000;
    if (const auto* speed = cJSON_GetObjectItemCaseSensitive(json.get(), "move_speed")) {
        const auto value = number(speed);
        if (value < 1 || value > INT32_MAX || value != std::floor(value))
            throw std::runtime_error("invalid motor move speed");
        calibration.move_speed = value;
    }
    return calibration;
}

inline std::optional<std::array<int, 2>> append_motor_target(cJSON* row, const Decision& decision,
    const MotorCalibration& calibration, const t120_motor_status* motor)
{
    if (!decision.camera_shift_px[0] && !decision.camera_shift_px[1])
        return std::nullopt;
    if (!motor || motor->pan < 0 || motor->tilt < 0 ||
        !motor->pan_max || !motor->tilt_max ||
        motor->pan_max > INT32_MAX || motor->tilt_max > INT32_MAX ||
        static_cast<uint32_t>(motor->pan) > motor->pan_max ||
        static_cast<uint32_t>(motor->tilt) > motor->tilt_max) {
        cJSON_AddStringToObject(row, "motor_plan", "unavailable");
        return std::nullopt;
    }
    if (motor->state != 0) {
        cJSON_AddStringToObject(row, "motor_plan", "busy");
        return std::nullopt;
    }
    const std::array<int64_t, 2> current{motor->pan, motor->tilt};
    const std::array<int64_t, 2> limits{motor->pan_max, motor->tilt_max};
    std::array<int, 2> targets{};
    for (size_t axis = 0; axis < 2; ++axis) {
        int64_t low = -current[axis], high = limits[axis] - current[axis];
        if (const auto limit = calibration.max_step_change[axis]) {
            low = std::max(low, -static_cast<int64_t>(*limit));
            high = std::min(high, static_cast<int64_t>(*limit));
        }
        const double steps = static_cast<double>(decision.camera_shift_px[axis]) / calibration.pixels_per_step[axis];
        targets[axis] = current[axis] + std::lround(std::clamp(steps, static_cast<double>(low),
                                                                  static_cast<double>(high)));
    }
    if (decision.prefer_pan && targets[0] != current[0] && targets[1] != current[1]) {
        targets[1] = current[1];
        cJSON_AddBoolToObject(row, "tilt_deferred_for_pan", true);
    }
    const int start[] = {motor->pan, motor->tilt};
    cJSON_AddItemToObject(row, "motor_position_steps", cJSON_CreateIntArray(start, 2));
    cJSON_AddItemToObject(row, "motor_target_steps", cJSON_CreateIntArray(targets.data(), 2));
    return targets;
}

}

#endif
