#ifndef NANODET_BOXES_H
#define NANODET_BOXES_H

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace nanodet {

constexpr int input_size = 320;
constexpr std::array<int, 4> strides{8, 16, 32, 64};
constexpr std::array<const char*, 13> labels{
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "bird",
    "cat", "dog", "horse", "sheep", "cow", "bear",
};

enum class BoxEncoding { nanodet, yolov6n };

constexpr int regression_channels(BoxEncoding encoding)
{
    return encoding == BoxEncoding::nanodet ? 32 : 4;
}

struct Crop {
    int x, y, edge;

    bool operator==(const Crop& other) const
    {
        return x == other.x && y == other.y && edge == other.edge;
    }
};

struct Detection {
    std::array<float, 4> xyxy;
    float logit;
    unsigned category;
    int horizontal_tile_clip = 0;
};

inline float distance(const float* logits)
{
    constexpr int bins = 8;
    const float peak = *std::max_element(logits, logits + bins);
    float weights = 0, weighted_bins = 0;
    for (int i = 0; i < bins; ++i) {
        const float weight = std::exp(logits[i] - peak);
        weights += weight;
        weighted_bins += i * weight;
    }
    return weighted_bins / weights;
}

inline void decode_head(const float* boxes, const float* scores, int stride,
                        Crop crop, float min_logit, std::vector<Detection>& detections,
                        BoxEncoding encoding = BoxEncoding::nanodet)
{
    const int side = input_size / stride;
    const float content = std::min(crop.edge, input_size);
    const float border = (input_size - content) / 2;
    const float scale = crop.edge / content;
    for (int cell = 0; cell < side * side; ++cell) {
        const float* scores_at_cell = scores + cell * labels.size();
        if (*std::max_element(scores_at_cell, scores_at_cell + labels.size()) < min_logit)
            continue;

        const float* offsets = boxes + cell * regression_channels(encoding);
        const bool distributed = encoding == BoxEncoding::nanodet;
        // YOLOv6n exports four distances from the center of each grid cell.
        const float center = distributed ? 0.0f : 0.5f;
        const float x = (cell % side + center) * stride;
        const float y = (cell / side + center) * stride;
        const auto offset = [&](int edge) {
            return stride * (distributed ? distance(offsets + 8 * edge) : offsets[edge]);
        };
        std::array<float, 4> box{
            x - offset(0), y - offset(1), x + offset(2), y + offset(3),
        };
        if (!std::all_of(box.begin(), box.end(), [](float n) { return std::isfinite(n); }))
            continue;
        const std::array<int, 4> origin{crop.x, crop.y, crop.x, crop.y};
        for (size_t i = 0; i < box.size(); ++i)
            box[i] = origin[i] + scale * std::clamp(box[i] - border, 0.0f, content);
        if (box[0] >= box[2] || box[1] >= box[3])
            continue;

        for (unsigned category = 0; category < labels.size(); ++category) {
            const float logit = scores_at_cell[category];
            if (std::isfinite(logit) && logit >= min_logit)
                detections.push_back({box, logit, category});
        }
    }
}

inline float area(const Detection& box)
{
    const auto& bounds = box.xyxy;
    return (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]);
}

inline float intersection_area(const Detection& a, const Detection& b)
{
    const auto& x = a.xyxy;
    const auto& y = b.xyxy;
    const float width = std::max(0.0f, std::min(x[2], y[2]) - std::max(x[0], y[0]));
    const float height = std::max(0.0f, std::min(x[3], y[3]) - std::max(x[1], y[1]));
    return width * height;
}

inline float intersection_over_union(const Detection& a, const Detection& b)
{
    const float intersection = intersection_area(a, b);
    return intersection / (area(a) + area(b) - intersection);
}

inline std::vector<Detection> suppress_overlaps(std::vector<Detection>& candidates,
                                                float iou_threshold = 0.65f)
{
    std::stable_sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
        return a.logit > b.logit;
    });

    std::vector<Detection> results;
    for (const auto& candidate : candidates) {
        if (std::none_of(results.begin(), results.end(), [&](const auto& retained) {
                return candidate.category == retained.category &&
                       intersection_over_union(candidate, retained) > iou_threshold;
            })) {
            results.push_back(candidate);
            if (results.size() == 300)
                break;
        }
    }
    return results;
}

inline std::vector<Detection> merge_horizontal_tiles(
    std::array<std::vector<Detection>, 2>& tile_candidates, const std::array<Crop, 2>& tiles)
{
    constexpr float overlap_threshold = 0.50f;
    constexpr float edge_tolerance = 1.0f;
    const float left_end = tiles[0].x + tiles[0].edge;
    const float right_start = tiles[1].x;
    const std::array<std::vector<Detection>, 2> by_tile{
        suppress_overlaps(tile_candidates[0], overlap_threshold),
        suppress_overlaps(tile_candidates[1], overlap_threshold),
    };
    std::vector<Detection> merged;
    for (size_t tile = 0; tile < by_tile.size(); ++tile) {
        const bool left_tile = tile == 0;
        const auto& other_tile = by_tile[1 - tile];
        for (const auto& fragment : by_tile[tile]) {
            const bool touches_seam = left_tile
                ? fragment.xyxy[2] >= left_end - edge_tolerance
                : fragment.xyxy[0] <= right_start + edge_tolerance;
            const bool duplicate = touches_seam &&
                std::any_of(other_tile.begin(), other_tile.end(), [&](const auto& complete) {
                    if (complete.category != fragment.category ||
                        (fragment.logit >= 0 && complete.logit < 0))
                        return false;
                    const auto& bounds = complete.xyxy;
                    // Keep a fragment if both tiles clip the object at opposite edges.
                    const bool spans_seam = left_tile
                        ? bounds[0] > right_start + edge_tolerance &&
                          bounds[2] > left_end + edge_tolerance
                        : bounds[2] < left_end - edge_tolerance &&
                          bounds[0] < right_start - edge_tolerance;
                    if (!spans_seam)
                        return false;
                    auto expected_fragment = complete;
                    if (left_tile)
                        expected_fragment.xyxy[2] = left_end;
                    else
                        expected_fragment.xyxy[0] = right_start;
                    return intersection_over_union(fragment, expected_fragment) >
                        overlap_threshold;
                });
            if (!duplicate) {
                auto detection = fragment;
                detection.horizontal_tile_clip = touches_seam ? (left_tile ? 1 : -1) : 0;
                merged.push_back(detection);
            }
        }
    }
    return suppress_overlaps(merged, overlap_threshold);
}

}

#endif
