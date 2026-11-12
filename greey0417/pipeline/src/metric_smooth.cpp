#include "metric_smooth.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "behavior_eval.h"  // for rect_iou
#include "pose_depth.h"     // for distanceMm

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

MetricSmoothConfig load_metric_smooth_config() {
    MetricSmoothConfig cfg;
    cfg.enable = read_env_bool("DMS_ONNX_METRIC_SMOOTH_ENABLE", cfg.enable);
    cfg.track_ttl_frames = std::max(1, read_env_int("DMS_ONNX_METRIC_TRACK_TTL", cfg.track_ttl_frames));
    cfg.match_iou_threshold = read_env_float("DMS_ONNX_METRIC_MATCH_IOU", cfg.match_iou_threshold);
    cfg.kps_alpha = read_env_float("DMS_ONNX_METRIC_KPS_ALPHA", cfg.kps_alpha);
    cfg.scalar_alpha = read_env_float("DMS_ONNX_METRIC_SCALAR_ALPHA", cfg.scalar_alpha);
    cfg.max_kps_step_mm = read_env_float("DMS_ONNX_METRIC_MAX_KPS_STEP_MM", cfg.max_kps_step_mm);
    cfg.max_scalar_step_mm = read_env_float("DMS_ONNX_METRIC_MAX_SCALAR_STEP_MM", cfg.max_scalar_step_mm);
    cfg.fill_missing_from_state = read_env_bool("DMS_ONNX_METRIC_FILL_MISSING", cfg.fill_missing_from_state);

    cfg.match_iou_threshold = std::clamp(cfg.match_iou_threshold, 0.05f, 0.95f);
    cfg.kps_alpha = std::clamp(cfg.kps_alpha, 0.01f, 1.0f);
    cfg.scalar_alpha = std::clamp(cfg.scalar_alpha, 0.01f, 1.0f);
    cfg.max_kps_step_mm = std::max(1.f, cfg.max_kps_step_mm);
    cfg.max_scalar_step_mm = std::max(1.f, cfg.max_scalar_step_mm);

    return cfg;
}

// ---------------------------------------------------------------------------
// Track management
// ---------------------------------------------------------------------------

void cleanup_metric_tracks(std::vector<MetricTrackState>& tracks, int frame_id,
                           const MetricSmoothConfig& cfg) {
    tracks.erase(
        std::remove_if(tracks.begin(), tracks.end(),
            [&](const MetricTrackState& t) {
                return (frame_id - t.last_seen_frame) > cfg.track_ttl_frames;
            }),
        tracks.end());
}

static MetricTrackState& match_or_create_metric_track(std::vector<MetricTrackState>& tracks,
                                                       int frame_id,
                                                       int& next_track_id,
                                                       const cv::Rect& bbox,
                                                       const MetricSmoothConfig& cfg) {
    int best_idx = -1;
    float best_iou = 0.f;
    for (int i = 0; i < static_cast<int>(tracks.size()); ++i) {
        const auto& t = tracks[i];
        if (t.last_seen_frame == frame_id) continue;
        float iou = rect_iou(t.bbox, bbox);
        if (iou > best_iou) {
            best_iou = iou;
            best_idx = i;
        }
    }
    if (best_idx >= 0 && best_iou >= cfg.match_iou_threshold) {
        auto& t = tracks[best_idx];
        t.bbox = bbox;
        t.last_seen_frame = frame_id;
        return t;
    }

    MetricTrackState t;
    t.id = next_track_id++;
    t.bbox = bbox;
    t.last_seen_frame = frame_id;
    tracks.push_back(t);
    return tracks.back();
}

// ---------------------------------------------------------------------------
// Smoothing helpers (validity)
// ---------------------------------------------------------------------------

static bool is_valid_distance_mm_local(float d) {
    return std::isfinite(d) && d > 1e-3f;
}

static bool is_valid_3d_point_local(const cv::Point3f& p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) && p.z > 1e-3f;
}

// ---------------------------------------------------------------------------
// smooth_scalar_inplace
// ---------------------------------------------------------------------------

void smooth_scalar_inplace(float& raw_value,
                           float& state,
                           bool& has_state,
                           const MetricSmoothConfig& cfg) {
    if (!is_valid_distance_mm_local(raw_value)) return;
    if (!has_state || !is_valid_distance_mm_local(state)) {
        state = raw_value;
        has_state = true;
        return;
    }
    float candidate = raw_value;
    float delta = candidate - state;
    if (std::abs(delta) > cfg.max_scalar_step_mm) {
        candidate = state + std::copysign(cfg.max_scalar_step_mm, delta);
    }
    state = state * (1.f - cfg.scalar_alpha) + candidate * cfg.scalar_alpha;
    raw_value = state;
}

// ---------------------------------------------------------------------------
// smooth_kps3d_inplace
// ---------------------------------------------------------------------------

void smooth_kps3d_inplace(std::vector<cv::Point3f>& raw_kps3d,
                          std::vector<cv::Point3f>& state_kps3d,
                          const MetricSmoothConfig& cfg) {
    if (raw_kps3d.empty()) return;
    if (state_kps3d.size() != raw_kps3d.size()) {
        state_kps3d.assign(raw_kps3d.size(),
            cv::Point3f(std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::quiet_NaN()));
    }

    for (size_t i = 0; i < raw_kps3d.size(); ++i) {
        const bool raw_valid = is_valid_3d_point_local(raw_kps3d[i]);
        const bool state_valid = is_valid_3d_point_local(state_kps3d[i]);
        if (!raw_valid) {
            if (cfg.fill_missing_from_state && state_valid) {
                raw_kps3d[i] = state_kps3d[i];
            }
            continue;
        }
        if (!state_valid) {
            state_kps3d[i] = raw_kps3d[i];
            continue;
        }

        float step = distanceMm(raw_kps3d[i], state_kps3d[i]);
        cv::Point3f candidate = raw_kps3d[i];
        if (is_valid_distance_mm_local(step) && step > cfg.max_kps_step_mm) {
            const float ratio = cfg.max_kps_step_mm / std::max(step, 1e-3f);
            candidate = state_kps3d[i] + (raw_kps3d[i] - state_kps3d[i]) * ratio;
        }

        state_kps3d[i] = state_kps3d[i] * (1.f - cfg.kps_alpha) + candidate * cfg.kps_alpha;
        raw_kps3d[i] = state_kps3d[i];
    }
}
