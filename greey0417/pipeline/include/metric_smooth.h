#pragma once

#include <vector>
#include <opencv2/opencv.hpp>
#include "config_env.h"

struct MetricSmoothConfig {
    bool enable{true};
    int track_ttl_frames{30};
    float match_iou_threshold{0.35f};
    float kps_alpha{0.28f};
    float scalar_alpha{0.20f};
    float max_kps_step_mm{260.f};
    float max_scalar_step_mm{120.f};
    bool fill_missing_from_state{false};
};

struct MetricTrackState {
    int id{-1};
    cv::Rect bbox;
    int last_seen_frame{-1};
    std::vector<cv::Point3f> kps3d_meas_state;
    std::vector<cv::Point3f> kps3d_est_state;
    float height_meas_state{-1.f};
    float height_est_state{-1.f};
    float shoulder_meas_state{-1.f};
    float shoulder_est_state{-1.f};
    bool has_height_meas{false};
    bool has_height_est{false};
    bool has_shoulder_meas{false};
    bool has_shoulder_est{false};
};

MetricSmoothConfig load_metric_smooth_config();
void cleanup_metric_tracks(std::vector<MetricTrackState>& tracks, int frame_id, const MetricSmoothConfig& cfg);
void smooth_scalar_inplace(float& raw_value, float& smooth_state, bool& has_state, const MetricSmoothConfig& cfg);
void smooth_kps3d_inplace(std::vector<cv::Point3f>& raw_kps3d, std::vector<cv::Point3f>& state_kps3d, const MetricSmoothConfig& cfg);
