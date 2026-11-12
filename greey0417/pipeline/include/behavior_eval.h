#pragma once

#include <vector>
#include <opencv2/opencv.hpp>
#include "config_env.h"
#include "detection.h"

struct BehaviorOnnxConfig {
    bool enable{true};
    bool use_dashboard_roi{false};
    cv::Rect2f dashboard_roi_norm{0.55f, 0.15f, 0.40f, 0.70f};
    std::vector<cv::Point2f> dashboard_roi_polygon_norm;

    float foot_score_threshold{0.55f};
    float head_score_threshold{0.72f};

    float knee_over_hip_norm{0.18f};
    float ankle_lift_norm{0.28f};
    float ankle_forward_norm{0.25f};
    float ankle_forward_abs_norm{0.30f};
    float knee_low_deg{70.f};
    float knee_high_deg{155.f};

    float head_lean_low_deg{18.f};
    float head_lean_high_deg{48.f};
    float head_forward_norm{0.20f};
    float bend_upright_deg{172.f};
    float bend_bent_deg{122.f};

    int confirm_frames{3};
    int recover_frames{1};
    int track_ttl_frames{30};
    float match_iou_threshold{0.35f};
};

struct BehaviorTrackState {
    int id{-1};
    cv::Rect bbox;
    int foot_counter{0};
    int head_counter{0};
    bool foot_active{false};
    bool head_active{false};
    int last_seen_frame{-1};
};

struct BehaviorEvalResult {
    float foot_score{0.f};
    float head_score{0.f};
    bool foot_raw{false};
    bool head_raw{false};
    float foot_left_score{0.f};
    float foot_right_score{0.f};
    bool foot_left_ankle_visible{false};
    bool foot_right_ankle_visible{false};
};

// Geometry helpers
cv::Rect norm_rect_to_image(const cv::Rect2f& norm, const cv::Size& size);
std::vector<cv::Point2f> norm_polygon_to_image(const std::vector<cv::Point2f>& norm_poly, const cv::Size& size);
bool point_in_rect(const cv::Point2f& p, const cv::Rect& r);
bool point_in_polygon(const cv::Point2f& p, const std::vector<cv::Point2f>& poly);
std::vector<cv::Point> polygon_to_draw_points(const std::vector<cv::Point2f>& poly);
float rect_iou(const cv::Rect& a, const cv::Rect& b);

BehaviorOnnxConfig load_behavior_onnx_config();
void cleanup_behavior_tracks(std::vector<BehaviorTrackState>& tracks, int frame_id, const BehaviorOnnxConfig& cfg);
void update_hysteresis(bool raw, int confirm_frames, int recover_frames,
                       int& confirm_count, int& recover_count, bool& stable_state);
BehaviorEvalResult evaluate_behavior(const PersonResult& r, const cv::Size& image_size, const BehaviorOnnxConfig& cfg);
