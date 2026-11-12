#pragma once

#include <vector>
#include <opencv2/opencv.hpp>
#include "config_env.h"
#include "detection.h"

enum class SeatRegion {
    FrontLeft = 0,
    FrontRight = 1,
    Rear = 2
};

struct SeatFilterConfig {
    float front_row_min_area_ratio{0.06f};
    float left_right_split_x_norm{0.50f};
    bool rear_bbox_only{true};
    bool behavior_only_copilot{true};
    bool front_keep_largest_only{true};
    bool use_front_left_roi{false};
    bool use_front_right_roi{false};
    cv::Rect2f front_left_roi_norm{};
    cv::Rect2f front_right_roi_norm{};
};

struct SeatCandidate {
    cv::Rect rect;
    cv::Rect expanded_rect;
    float score{0.f};
    int cls{0};
    SeatRegion region{SeatRegion::Rear};
    bool is_passenger{false};
    bool is_babyseat{false};
    float seat_roi_overlap_area{0.f};
    bool seat_roi_filter_enabled{false};
};

const char* seat_region_name(SeatRegion region);
SeatFilterConfig load_seat_filter_config();
bool has_manual_front_seat_roi(const SeatFilterConfig& cfg, SeatRegion region);
float front_seat_roi_overlap_area(const cv::Rect& rect,
                                  SeatRegion region,
                                  const cv::Size& image_size,
                                  const SeatFilterConfig& cfg);
SeatRegion classify_seat_region(const cv::Rect& rect, const cv::Size& image_size, const SeatFilterConfig& cfg);
cv::Rect enlarge_rect(const cv::Rect& rect, float ratio, const cv::Size& image_size);
void append_selected_candidates(const std::vector<SeatCandidate>& src, bool keep_largest_only, std::vector<SeatCandidate>& dst);
const SeatCandidate* find_largest_passenger_candidate(const std::vector<SeatCandidate>& src);
bool is_primary_face_candidate(const SeatCandidate& cand, const SeatCandidate* front_left_primary, const SeatCandidate* front_right_primary);
