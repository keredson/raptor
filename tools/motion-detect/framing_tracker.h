#ifndef FRAMING_TRACKER_H
#define FRAMING_TRACKER_H

#include "nanodet_boxes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace framing {

using Point = std::array<float, 2>;

struct Settings {
    float candidate_score_floor = 0.25f;
    float confirmation_evidence = 0.45f;
    float evidence_decay_seconds = 1.5f;
    float lookahead_seconds = 0.45f;
    float edge_trigger = 0.20f;
    float edge_target = 0.30f;
    float center_tolerance = 0.10f;
    int64_t center_delay_us = 15000000;
    int64_t max_velocity_gap_us = 350000;
    std::array<float, nanodet::labels.size()> class_weights{
        5, 2, 2, 2, 2, 2, 1, 3, 3, 3, 3, 3, 3,
    };
};

struct Observation {
    std::array<float, 4> box;
    float score;
    unsigned category;
    int horizontal_tile_clip = 0;
};

struct Decision {
    Point camera_shift_px{};
    std::vector<unsigned> at_risk;
    unsigned active_tracks = 0;
    unsigned edge_recovery_track = 0;
    bool prefer_pan = false;
};

class Tracker {
public:
    Tracker(int width, int height, Settings settings = {})
        : frame_{static_cast<float>(width), static_cast<float>(height)}, settings_(settings)
    {
    }

    void view_changed()
    {
        tracks_.clear();
        centering_ = {};
        last_pan_direction_ = 0;
        edge_contact_ = {};
    }

    bool compensate_view_shift(Point shift)
    {
        for (size_t axis = 0; axis < 2; ++axis) {
            if (std::abs(shift[axis]) >= frame_[axis]) {
                view_changed();
                return false;
            }
        }
        for (auto& track : tracks_) {
            for (size_t axis = 0; axis < 2; ++axis)
                track.camera_shift[axis] += shift[axis];
            track.after_move = true;
        }
        centering_ = {};
        return true;
    }

    void accept_move(const Decision& decision)
    {
        if (decision.camera_shift_px[0] != 0) {
            last_pan_direction_ = decision.camera_shift_px[0] > 0 ? 1 : -1;
            edge_contact_ = {};
        }
        float best_confidence = 0.5f;
        for (auto& track : tracks_) {
            if (decision.edge_recovery_track) {
                if (track.id == decision.edge_recovery_track)
                    track.recovery_used = true;
            } else if (decision.camera_shift_px[0] != 0 && !track.recovery_used &&
                       track.observation.category == 0 && track.confidence >= best_confidence &&
                       std::find(decision.at_risk.begin(), decision.at_risk.end(), track.id) !=
                           decision.at_risk.end()) {
                edge_contact_ = {track.id, last_frame_, -1};
                best_confidence = track.confidence;
            }
        }
    }

    void remember_clipped_person(int64_t timestamp, const std::vector<Observation>& observations)
    {
        if (!edge_contact_.track || timestamp - edge_contact_.pan_started > post_move_max_age_us)
            return;
        const float margin = frame_[0] * clipped_margin;
        for (const auto& obs : observations) {
            if (obs.category != 0 || obs.score < 0.5f)
                continue;
            const float clearance = last_pan_direction_ < 0 ? obs.box[0] : frame_[0] - obs.box[2];
            if (clearance <= margin) {
                edge_contact_.seen = timestamp;
                return;
            }
        }
    }

    Decision update(int64_t timestamp, nanodet::Crop crop, std::vector<Observation> observations)
    {
        if (timestamp <= last_frame_)
            return {};
        if (last_frame_ >= 0 && timestamp - last_frame_ > settings_.max_velocity_gap_us)
            centering_ = {};
        last_frame_ = timestamp;
        tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), [&](const Track& track) {
            return timestamp - track.seen > age_limit(track);
        }), tracks_.end());
        observations.erase(std::remove_if(observations.begin(), observations.end(),
                                          [&](const Observation& obs) { return !eligible(obs); }),
                           observations.end());
        if (observations.size() > max_tracks) {
            std::stable_sort(observations.begin(), observations.end(), [](const auto& a, const auto& b) {
                return a.score > b.score;
            });
            observations.resize(max_tracks);
        }
        remember_clipped_person(timestamp, observations);
        associate(timestamp, crop, observations);
        return score_view(timestamp);
    }

private:
    static constexpr size_t max_tracks = 16;
    static constexpr int64_t max_age_us = 700000;
    static constexpr int64_t post_move_max_age_us = 1200000;
    static constexpr float clipped_margin = 0.015f;
    struct AxisMotion {
        float speed = 0;
        int consistent_steps = 0;
        int edge_direction = 0;
        int64_t edge_advanced = 0;
        int64_t sampled = 0;
    };

    struct Track {
        Observation observation;
        std::array<bool, 2> cropped;
        std::array<AxisMotion, 2> motion;
        int64_t seen;
        unsigned id;
        float confidence;
        float evidence;
        unsigned sightings = 1;
        Point camera_shift{};
        bool after_move = false;
        bool recovery_used = false;
    };

    struct Match {
        float distance;
        size_t track;
        size_t observation;
    };

    struct Coverage {
        std::array<float, 4> bounds;
        float weight;
    };

    struct PersonTop {
        float y;
        float weight;
    };

    struct Scene {
        std::vector<Coverage> subjects;
        std::vector<Coverage> insets;
        std::vector<PersonTop> person_tops;
    };

    struct Centering {
        int direction = 0;
        int64_t since = 0;
    };

    struct EdgeContact {
        unsigned track = 0;
        int64_t pan_started = 0;
        int64_t seen = -1;
    };

    static float center(const Observation& obs, size_t axis)
    {
        return (obs.box[axis] + obs.box[axis + 2]) / 2;
    }

    static int64_t age_limit(const Track& track)
    {
        return track.after_move ? post_move_max_age_us : max_age_us;
    }

    unsigned clipped_edges(const Track& track, const Observation& obs, size_t axis) const
    {
        const auto& previous = track.observation;
        const bool low = previous.box[axis] <= 1 || obs.box[axis] <= 1 ||
                         (axis == 0 && (previous.horizontal_tile_clip < 0 || obs.horizontal_tile_clip < 0));
        const bool high = previous.box[axis + 2] >= frame_[axis] - 1 ||
                          obs.box[axis + 2] >= frame_[axis] - 1 ||
                          (axis == 0 && (previous.horizontal_tile_clip > 0 || obs.horizontal_tile_clip > 0));
        return (low ? 1u : 0u) | (high ? 2u : 0u);
    }

    float compensated_displacement(const Track& track, const Observation& obs, size_t axis,
                                   unsigned clipped) const
    {
        if (clipped == 1 || clipped == 2) {
            const size_t visible = clipped == 1 ? axis + 2 : axis;
            const auto& previous = track.observation;
            return obs.box[visible] - previous.box[visible] + track.camera_shift[axis];
        }
        return center(obs, axis) - center(track.observation, axis) + track.camera_shift[axis];
    }

    bool eligible(const Observation& obs) const
    {
        return obs.category < settings_.class_weights.size() &&
               settings_.class_weights[obs.category] > 0 &&
               obs.score >= settings_.candidate_score_floor && obs.score <= 1 &&
               obs.box[0] >= 0 && obs.box[0] < obs.box[2] && obs.box[2] <= frame_[0] &&
               obs.box[1] >= 0 && obs.box[1] < obs.box[3] && obs.box[3] <= frame_[1];
    }

    bool confirmed(const Track& track) const
    {
        return track.sightings >= 2 && track.evidence >= settings_.confirmation_evidence;
    }

    std::array<bool, 2> crop_clipped(const Observation& obs, nanodet::Crop crop) const
    {
        std::array<bool, 2> clipped{};
        if (crop.edge <= 0)
            return clipped;
        const std::array<int, 2> start{crop.x, crop.y};
        for (size_t axis = 0; axis < 2; ++axis) {
            const int end = start[axis] + crop.edge;
            clipped[axis] = clipped[axis] || (start[axis] > 0 && obs.box[axis] <= start[axis] + 2) ||
                            (end < frame_[axis] && obs.box[axis + 2] >= end - 2);
        }
        return clipped;
    }

    void observe(Track& track, const Observation& obs, nanodet::Crop crop, int64_t timestamp) const
    {
        const auto clipped = crop_clipped(obs, crop);
        const auto elapsed = timestamp - track.seen;
        const float seconds = elapsed / 1000000.0f;
        for (size_t axis = 0; axis < 2; ++axis) {
            auto& motion = track.motion[axis];
            const unsigned edges = clipped_edges(track, obs, axis);
            if (elapsed > (track.after_move ? post_move_max_age_us : settings_.max_velocity_gap_us)) {
                motion = {};
                continue;
            }
            if (edges == 3 || clipped[axis] || track.cropped[axis]) {
                if (timestamp - motion.sampled > post_move_max_age_us)
                    motion = {};
                continue;
            }
            const float shift = track.camera_shift[axis];
            const float speed = compensated_displacement(track, obs, axis, edges) / seconds;
            motion.sampled = timestamp;
            const float minimum_speed = frame_[axis] * 0.025f;
            if (std::abs(speed) < minimum_speed) {
                motion.speed = 0;
                motion.consistent_steps = 0;
                continue;
            }
            const int direction = speed > 0 ? 1 : -1;
            const size_t leading = direction > 0 ? axis + 2 : axis;
            const bool seam_leading = axis == 0 && (obs.horizontal_tile_clip == direction ||
                track.observation.horizontal_tile_clip == direction);
            const float edge_speed = seam_leading ? speed :
                (obs.box[leading] - track.observation.box[leading] + shift) / seconds;
            // A tile seam pins the leading edge. For a frame edge, continue
            // requiring outward motion before forecasting beyond the frame.
            if (direction * edge_speed >= minimum_speed) {
                motion.edge_advanced = timestamp;
                motion.edge_direction = direction;
            }
            if (motion.consistent_steps && direction * motion.speed > 0) {
                motion.speed = (motion.speed + speed) / 2;
                motion.consistent_steps = 2;
            } else {
                motion.speed = speed;
                motion.consistent_steps = 1;
            }
        }
        track.observation = obs;
        track.cropped = clipped;
        track.seen = timestamp;
        track.camera_shift = {};
        track.after_move = false;
        const float edge = frame_[0] * clipped_margin;
        if (obs.score >= 0.5f && obs.box[0] > edge && obs.box[2] < frame_[0] - edge)
            track.recovery_used = false;
        const float decay = std::exp(-seconds / settings_.evidence_decay_seconds);
        track.evidence = std::min(2 * settings_.confirmation_evidence,
                                  decay * track.evidence + obs.score - settings_.candidate_score_floor);
        track.confidence += std::min(1.0f, 2 * seconds) * (obs.score - track.confidence);
        if (track.sightings < 2)
            ++track.sightings;
    }

    float match_distance(const Track& track, const Observation& obs, int64_t timestamp) const
    {
        if (track.observation.category != obs.category)
            return -1;
        const auto velocity_gap = track.after_move ? post_move_max_age_us : settings_.max_velocity_gap_us;
        const float elapsed = std::min(timestamp - track.seen, velocity_gap) / 1000000.0f;
        const float max_residual = std::min(0.8f, 0.4f + 0.6f * obs.score);
        float distance = 0;
        for (size_t axis = 0; axis < 2; ++axis) {
            const float width = std::max({obs.box[axis + 2] - obs.box[axis],
                                         track.observation.box[axis + 2] - track.observation.box[axis],
                                         frame_[axis] * 0.02f});
            const auto& motion = track.motion[axis];
            const float offset = compensated_displacement(track, obs, axis,
                                                          clipped_edges(track, obs, axis));
            const float residual = motion.consistent_steps >= 2 ?
                std::min(std::abs(offset - motion.speed * elapsed), std::abs(offset) + width * 0.10f) :
                std::abs(offset);
            if (residual > width * max_residual)
                return -1;
            distance += residual / width;
        }
        return distance + 0.5f * (1 - obs.score) + (confirmed(track) ? 0.0f : 0.5f);
    }

    void associate(int64_t timestamp, nanodet::Crop crop, const std::vector<Observation>& observations)
    {
        std::vector<Match> matches;
        for (size_t track = 0; track < tracks_.size(); ++track) {
            for (size_t obs = 0; obs < observations.size(); ++obs) {
                const float distance = match_distance(tracks_[track], observations[obs], timestamp);
                if (distance >= 0)
                    matches.push_back({distance, track, obs});
            }
        }
        std::stable_sort(matches.begin(), matches.end(), [](const Match& a, const Match& b) {
            return a.distance < b.distance;
        });
        std::array<bool, max_tracks> matched_tracks{}, matched_observations{};
        for (const auto& match : matches) {
            if (matched_tracks[match.track] || matched_observations[match.observation])
                continue;
            observe(tracks_[match.track], observations[match.observation], crop, timestamp);
            matched_tracks[match.track] = matched_observations[match.observation] = true;
        }
        tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), [&](const Track& track) {
            return track.seen != timestamp && !confirmed(track);
        }), tracks_.end());
        for (size_t i = 0; i < observations.size() && tracks_.size() < max_tracks; ++i) {
            if (!matched_observations[i]) {
                const auto& obs = observations[i];
                tracks_.push_back({obs, crop_clipped(obs, crop), {}, timestamp, next_id_++,
                                   obs.score, obs.score - settings_.candidate_score_floor});
            }
        }
    }

    float coverage_score(const std::vector<Coverage>& subjects, Point shift) const
    {
        float score = 0;
        for (const auto& subject : subjects) {
            const auto& bounds = subject.bounds;
            float visible = 1;
            for (size_t axis = 0; axis < 2; ++axis) {
                const float low = std::max(bounds[axis], shift[axis]);
                const float high = std::min(bounds[axis + 2], shift[axis] + frame_[axis]);
                visible *= std::max(0.0f, high - low) / (bounds[axis + 2] - bounds[axis]);
            }
            score += visible * subject.weight;
        }
        return score;
    }

    Point center_shift(int64_t timestamp, Point center, bool fresh)
    {
        Point shift{};
        if (settings_.center_delay_us <= 0)
            return shift;
        for (size_t axis = 0; axis < 2; ++axis) {
            auto& state = centering_[axis];
            const float offset = center[axis] - frame_[axis] * 0.5f;
            if (!fresh || std::abs(offset) <= frame_[axis] * settings_.center_tolerance) {
                state = {};
                continue;
            }
            const int direction = offset < 0 ? -1 : 1;
            if (state.direction != direction)
                state = {direction, timestamp};
            if (timestamp - state.since >= settings_.center_delay_us)
                shift[axis] = offset;
        }
        return shift;
    }

    std::array<float, 2> person_top_scores(const Scene& scene, float y) const
    {
        std::array<float, 2> scores{};
        for (const auto& top : scene.person_tops) {
            const float above = std::max(0.0f, y - top.y);
            const float below = std::max(0.0f, top.y - (y + frame_[1]));
            const float shortfall = std::max(0.0f, frame_[1] * settings_.edge_target - (top.y - y));
            scores[0] -= (above + below) * top.weight / frame_[1];
            scores[1] -= shortfall * top.weight / frame_[1];
        }
        return scores;
    }

    Point best_shift(const Scene& scene, Point low, Point high, Point preferred) const
    {
        std::array<std::vector<float>, 2> options;
        for (size_t axis = 0; axis < 2; ++axis) {
            auto& shifts = options[axis];
            shifts = {0, low[axis], high[axis]};
            if (low[axis] == high[axis])
                continue;
            const auto add = [&](float shift) {
                shifts.push_back(std::clamp(shift, low[axis], high[axis]));
            };
            for (const auto* group : {&scene.subjects, &scene.insets}) {
                for (const auto& subject : *group) {
                    add(subject.bounds[axis]);
                    add(subject.bounds[axis + 2] - frame_[axis]);
                }
            }
            if (axis == 1) {
                for (const auto& top : scene.person_tops) {
                    add(top.y);
                    add(top.y - frame_[1]);
                    add(top.y - frame_[1] * settings_.edge_target);
                }
            }
            std::sort(shifts.begin(), shifts.end());
            shifts.erase(std::unique(shifts.begin(), shifts.end()), shifts.end());
        }

        Point best{};
        std::array<float, 5> best_score{};
        best_score.fill(-INFINITY);
        for (float y : options[1]) {
            const auto top = person_top_scores(scene, y);
            for (float x : options[0]) {
                const Point shift{x, y};
                // Keep people’s top edges visible, then leave room above them.
                // With equal headroom, keep the group visible and improve its margins.
                const std::array<float, 5> score{
                    top[0], top[1], coverage_score(scene.subjects, shift),
                    coverage_score(scene.insets, shift),
                    -(std::abs(x - preferred[0]) / frame_[0] + std::abs(y - preferred[1]) / frame_[1]),
                };
                constexpr float epsilon = 0.00001f;
                for (size_t i = 0; i < score.size(); ++i) {
                    if (score[i] > best_score[i] + epsilon) {
                        best = shift;
                        best_score = score;
                        break;
                    }
                    if (score[i] < best_score[i] - epsilon)
                        break;
                }
            }
        }
        return best;
    }

    int recovery_direction(const Track& track, int64_t timestamp) const
    {
        if (track.recovery_used || track.confidence < 0.5f || track.observation.category != 0)
            return 0;
        const auto& box = track.observation.box;
        const auto& motion = track.motion[0];
        const int direction = motion.edge_direction;
        const float margin = frame_[0] * clipped_margin;
        if (motion.consistent_steps >= 2 && motion.speed * direction > 0 &&
            timestamp - motion.edge_advanced <= post_move_max_age_us) {
            const float travel = motion.speed * (timestamp - track.seen) / 1000000.0f;
            const float shift = travel - track.camera_shift[0];
            if (direction < 0 && std::min(box[0], box[0] + shift) <= margin)
                return -1;
            if (direction > 0 && std::max(box[2], box[2] + shift) >= frame_[0] - margin)
                return 1;
        }
        if (last_pan_direction_ < 0 && track.camera_shift[0] < 0 && box[0] <= margin)
            return -1;
        if (last_pan_direction_ > 0 && track.camera_shift[0] > 0 && box[2] >= frame_[0] - margin)
            return 1;
        return 0;
    }

    Decision score_view(int64_t timestamp)
    {
        Decision result;
        Scene scene;
        Point edge_low{}, edge_high{};
        Point group_center{};
        const float recovery_distance = frame_[0] * 0.20f;
        Point recovery_room{recovery_distance, recovery_distance};
        float group_weight = 0;
        float recovery_weight = 0;
        int recovery = 0;
        unsigned recovery_track = 0;
        bool fresh_group = true;
        bool head_near_top = false;
        const auto protect_visible = [&](const std::array<float, 4>& bounds) {
            recovery_room[0] = std::min(recovery_room[0], frame_[0] - bounds[2]);
            recovery_room[1] = std::min(recovery_room[1], bounds[0]);
        };
        for (const auto& track : tracks_) {
            if (track.seen == timestamp && track.observation.category == 0 &&
                track.observation.score >= 0.5f && track.observation.box[1] < frame_[1] * 0.05f)
                head_near_top = true;
            if (!confirmed(track)) {
                if (track.seen == timestamp && track.observation.score >= 0.5f)
                    protect_visible(track.observation.box);
                continue;
            }
            auto bounds = track.observation.box;
            const auto age = timestamp - track.seen;
            if (age == 0 && track.id == edge_contact_.track && edge_contact_.seen != timestamp &&
                track.observation.score >= 0.5f) {
                const float clearance = last_pan_direction_ < 0 ? bounds[0] : frame_[0] - bounds[2];
                if (clearance >= frame_[0] * settings_.edge_trigger)
                    edge_contact_ = {};
            }
            fresh_group = fresh_group && age == 0;
            const float weight = settings_.class_weights[track.observation.category] *
                                 (track.confidence - settings_.candidate_score_floor) *
                                 (1.0f - 0.5f * age / age_limit(track));
            group_weight += weight;
            for (size_t axis = 0; axis < 2; ++axis) {
                bounds[axis] -= track.camera_shift[axis];
                bounds[axis + 2] -= track.camera_shift[axis];
                group_center[axis] += (bounds[axis] + bounds[axis + 2]) * 0.5f * weight;
            }
            bool at_risk = false;
            for (size_t axis = 0; axis < 2 && age == 0; ++axis) {
                const auto& motion = track.motion[axis];
                const bool reliable = motion.consistent_steps >= 2 && motion.edge_direction * motion.speed > 0 &&
                                      timestamp - motion.edge_advanced <= max_age_us;
                const float travel = reliable ? motion.speed * settings_.lookahead_seconds : 0;
                bounds[axis] += std::min(0.0f, travel);
                bounds[axis + 2] += std::max(0.0f, travel);
                const float edge = frame_[axis] * settings_.edge_trigger;
                const float inset = frame_[axis] * settings_.edge_target;
                if (bounds[axis] < edge) {
                    edge_low[axis] = std::min(edge_low[axis], bounds[axis] - inset);
                    at_risk = true;
                }
                if (bounds[axis + 2] > frame_[axis] - edge) {
                    edge_high[axis] = std::max(edge_high[axis], bounds[axis + 2] + inset - frame_[axis]);
                    at_risk = true;
                }
            }
            if (at_risk)
                result.at_risk.push_back(track.id);
            if (age == 0) {
                protect_visible(bounds);
            } else if (weight > recovery_weight) {
                const int direction = recovery_direction(track, timestamp);
                if (direction) {
                    recovery = direction;
                    recovery_track = track.id;
                    recovery_weight = weight;
                }
            }
            scene.subjects.push_back({bounds, weight});
            if (track.observation.category == 0)
                scene.person_tops.push_back({bounds[1], weight});
            for (size_t axis = 0; axis < 2; ++axis) {
                const float inset = frame_[axis] * settings_.edge_target;
                bounds[axis] -= inset;
                bounds[axis + 2] += inset;
            }
            scene.insets.push_back({bounds, weight});
        }
        result.active_tracks = scene.subjects.size();
        if (group_weight > 0)
            for (float& coordinate : group_center)
                coordinate /= group_weight;
        const Point center = center_shift(timestamp, group_center, fresh_group && group_weight > 0);
        if (!result.at_risk.empty())
            result.camera_shift_px = best_shift(scene, edge_low, edge_high, {});
        if (edge_contact_.track && edge_contact_.seen >= 0 && timestamp - edge_contact_.seen <= 500000) {
            recovery = last_pan_direction_;
            recovery_track = edge_contact_.track;
        }
        if (result.camera_shift_px[0] == 0 && recovery) {
            // Make one short follow-through after a lost edge track, with
            // room for the subjects we can still see.
            const float distance = recovery_room[recovery > 0];
            if (distance >= frame_[0] * 0.02f) {
                result.camera_shift_px = {recovery * distance, 0};
                result.edge_recovery_track = recovery_track;
            }
        }
        result.prefer_pan = !head_near_top && result.camera_shift_px[0] != 0;
        if (result.camera_shift_px == Point{} && center != Point{}) {
            Point low{}, high{};
            for (size_t axis = 0; axis < 2; ++axis) {
                low[axis] = std::min(0.0f, center[axis]);
                high[axis] = std::max(0.0f, center[axis]);
            }
            result.camera_shift_px = best_shift(scene, low, high, center);
        }
        return result;
    }

    Point frame_;
    Settings settings_;
    std::vector<Track> tracks_;
    std::array<Centering, 2> centering_{};
    EdgeContact edge_contact_{};
    int last_pan_direction_ = 0;
    int64_t last_frame_ = -1;
    unsigned next_id_ = 1;
};

}

#endif
