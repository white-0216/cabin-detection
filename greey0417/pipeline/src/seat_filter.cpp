#include "seat_filter.h"

#include <algorithm>
#include <cmath>

namespace {

bool is_valid_norm_roi(const cv::Rect2f& roi) {
    return std::isfinite(roi.x) && std::isfinite(roi.y) &&
           std::isfinite(roi.width) && std::isfinite(roi.height) &&
           roi.width > 1e-6f && roi.height > 1e-6f;
}

cv::Rect norm_roi_to_image(const cv::Rect2f& norm_roi, const cv::Size& image_size) {
    if (!is_valid_norm_roi(norm_roi) || image_size.width <= 0 || image_size.height <= 0) {
        return cv::Rect();
    }
    const int x1 = std::clamp(static_cast<int>(std::floor(norm_roi.x * image_size.width)), 0, image_size.width);
    const int y1 = std::clamp(static_cast<int>(std::floor(norm_roi.y * image_size.height)), 0, image_size.height);
    const int x2 = std::clamp(static_cast<int>(std::ceil((norm_roi.x + norm_roi.width) * image_size.width)),
                              0, image_size.width);
    const int y2 = std::clamp(static_cast<int>(std::ceil((norm_roi.y + norm_roi.height) * image_size.height)),
                              0, image_size.height);
    if (x2 <= x1 || y2 <= y1) {
        return cv::Rect();
    }
    return cv::Rect(x1, y1, x2 - x1, y2 - y1);
}

cv::Rect2f sanitize_norm_roi(const cv::Rect2f& roi) {
    const float x1 = std::clamp(roi.x, 0.f, 1.f);
    const float y1 = std::clamp(roi.y, 0.f, 1.f);
    const float x2 = std::clamp(roi.x + roi.width, 0.f, 1.f);
    const float y2 = std::clamp(roi.y + roi.height, 0.f, 1.f);
    if (!(x2 > x1 && y2 > y1)) {
        return cv::Rect2f();
    }
    return cv::Rect2f(x1, y1, x2 - x1, y2 - y1);
}

bool candidate_is_better_for_roi_filter(const SeatCandidate& lhs, const SeatCandidate* rhs) {
    if (!rhs) return true;
    if (std::abs(lhs.seat_roi_overlap_area - rhs->seat_roi_overlap_area) > 1e-6f) {
        return lhs.seat_roi_overlap_area > rhs->seat_roi_overlap_area;
    }
    if (lhs.rect.area() != rhs->rect.area()) {
        return lhs.rect.area() > rhs->rect.area();
    }
    if (std::abs(lhs.score - rhs->score) > 1e-6f) {
        return lhs.score > rhs->score;
    }
    return lhs.rect.x < rhs->rect.x;
}

void append_manual_roi_group(const std::vector<const SeatCandidate*>& group,
                             std::vector<SeatCandidate>& dst) {
    if (group.empty()) return;
    if (group.size() == 1) {
        dst.push_back(*group.front());
        return;
    }
    const SeatCandidate* best = nullptr;
    for (const SeatCandidate* cand : group) {
        if (candidate_is_better_for_roi_filter(*cand, best)) {
            best = cand;
        }
    }
    if (best) {
        dst.push_back(*best);
    }
}

}  // namespace

const char* seat_region_name(SeatRegion region) {
    switch (region) {
        case SeatRegion::FrontLeft: return "front_left";
        case SeatRegion::FrontRight: return "front_right";
        case SeatRegion::Rear: return "rear";
    }
    return "unknown";
}

SeatFilterConfig load_seat_filter_config() {
    SeatFilterConfig cfg;
    cfg.front_row_min_area_ratio =
        read_env_float("DMS_ONNX_FRONT_ROW_MIN_AREA_RATIO", cfg.front_row_min_area_ratio);
    cfg.left_right_split_x_norm =
        read_env_float("DMS_ONNX_LEFT_RIGHT_SPLIT_X_NORM", cfg.left_right_split_x_norm);
    cfg.rear_bbox_only = read_env_bool("DMS_ONNX_REAR_BBOX_ONLY", cfg.rear_bbox_only);
    cfg.behavior_only_copilot = read_env_bool("DMS_ONNX_BEHAVIOR_ONLY_COPILOT", cfg.behavior_only_copilot);
    cfg.front_keep_largest_only = read_env_bool("DMS_ONNX_FRONT_KEEP_LARGEST_ONLY", cfg.front_keep_largest_only);
    cv::Rect2f front_left_roi;
    if (parse_norm_rect_env("DMS_FRONT_LEFT_ROI", front_left_roi) ||
        parse_norm_rect_env("DMS_ONNX_FRONT_LEFT_ROI", front_left_roi)) {
        cfg.front_left_roi_norm = sanitize_norm_roi(front_left_roi);
        cfg.use_front_left_roi = is_valid_norm_roi(cfg.front_left_roi_norm);
    }
    cv::Rect2f front_right_roi;
    if (parse_norm_rect_env("DMS_FRONT_RIGHT_ROI", front_right_roi) ||
        parse_norm_rect_env("DMS_ONNX_FRONT_RIGHT_ROI", front_right_roi)) {
        cfg.front_right_roi_norm = sanitize_norm_roi(front_right_roi);
        cfg.use_front_right_roi = is_valid_norm_roi(cfg.front_right_roi_norm);
    }
    cfg.front_row_min_area_ratio = std::clamp(cfg.front_row_min_area_ratio, 0.001f, 0.95f);
    cfg.left_right_split_x_norm = std::clamp(cfg.left_right_split_x_norm, 0.05f, 0.95f);
    return cfg;
}

bool has_manual_front_seat_roi(const SeatFilterConfig& cfg, SeatRegion region) {
    if (region == SeatRegion::FrontLeft) {
        return cfg.use_front_left_roi && is_valid_norm_roi(cfg.front_left_roi_norm);
    }
    if (region == SeatRegion::FrontRight) {
        return cfg.use_front_right_roi && is_valid_norm_roi(cfg.front_right_roi_norm);
    }
    return false;
}

float front_seat_roi_overlap_area(const cv::Rect& rect,
                                  SeatRegion region,
                                  const cv::Size& image_size,
                                  const SeatFilterConfig& cfg) {
    if (rect.area() <= 0 || !has_manual_front_seat_roi(cfg, region)) {
        return 0.f;
    }
    const cv::Rect roi = (region == SeatRegion::FrontLeft)
        ? norm_roi_to_image(cfg.front_left_roi_norm, image_size)
        : norm_roi_to_image(cfg.front_right_roi_norm, image_size);
    const cv::Rect inter = rect & roi;
    return (inter.area() > 0) ? static_cast<float>(inter.area()) : 0.f;
}

SeatRegion classify_seat_region(const cv::Rect& rect,
                                const cv::Size& image_size,
                                const SeatFilterConfig& cfg) {
    const float cx = rect.x + rect.width * 0.5f;
    const float cx_norm = cx / std::max(1.f, static_cast<float>(image_size.width));
    const float image_area = std::max(1.f, static_cast<float>(image_size.area()));
    const float area_ratio = static_cast<float>(rect.area()) / image_area;
    if (area_ratio < cfg.front_row_min_area_ratio) {
        return SeatRegion::Rear;
    }
    const float left_overlap = front_seat_roi_overlap_area(rect, SeatRegion::FrontLeft, image_size, cfg);
    const float right_overlap = front_seat_roi_overlap_area(rect, SeatRegion::FrontRight, image_size, cfg);
    if (left_overlap > 0.f || right_overlap > 0.f) {
        return (left_overlap >= right_overlap) ? SeatRegion::FrontLeft : SeatRegion::FrontRight;
    }
    return (cx_norm < cfg.left_right_split_x_norm)
        ? SeatRegion::FrontLeft
        : SeatRegion::FrontRight;
}

cv::Rect enlarge_rect(const cv::Rect& rect,
                      float ratio,
                      const cv::Size& image_size) {
    if (rect.area() <= 0) {
        return cv::Rect();
    }
    const float dw = rect.width * ratio;
    const float dh = rect.height * ratio;
    const int x1 = static_cast<int>(std::floor(rect.x - dw));
    const int y1 = static_cast<int>(std::floor(rect.y - dh));
    const int x2 = static_cast<int>(std::ceil(rect.x + rect.width + dw));
    const int y2 = static_cast<int>(std::ceil(rect.y + rect.height + dh));
    return clampRect(cv::Rect(x1, y1, x2 - x1, y2 - y1), image_size);
}

void append_selected_candidates(const std::vector<SeatCandidate>& src,
                                bool keep_largest_only,
                                std::vector<SeatCandidate>& dst) {
    if (src.empty()) return;
    bool use_manual_roi_filter = false;
    for (const auto& cand : src) {
        if (cand.seat_roi_filter_enabled) {
            use_manual_roi_filter = true;
            break;
        }
    }
    if (use_manual_roi_filter) {
        std::vector<const SeatCandidate*> passenger_group;
        std::vector<const SeatCandidate*> babyseat_group;
        std::vector<const SeatCandidate*> other_group;
        for (const auto& cand : src) {
            if (cand.is_babyseat) {
                babyseat_group.push_back(&cand);
            } else if (cand.is_passenger) {
                passenger_group.push_back(&cand);
            } else {
                other_group.push_back(&cand);
            }
        }
        append_manual_roi_group(babyseat_group, dst);
        append_manual_roi_group(passenger_group, dst);
        if (!other_group.empty()) {
            if (!keep_largest_only || other_group.size() == 1) {
                for (const SeatCandidate* cand : other_group) {
                    dst.push_back(*cand);
                }
            } else {
                append_manual_roi_group(other_group, dst);
            }
        }
        return;
    }
    if (!keep_largest_only) {
        dst.insert(dst.end(), src.begin(), src.end());
        return;
    }

    const SeatCandidate* largest_passenger = nullptr;
    for (const auto& cand : src) {
        if (cand.is_babyseat) {
            dst.push_back(cand);
            continue;
        }
        if (!cand.is_passenger) {
            continue;
        }
        if (!largest_passenger || cand.rect.area() > largest_passenger->rect.area()) {
            largest_passenger = &cand;
        }
    }
    if (largest_passenger) {
        dst.push_back(*largest_passenger);
    }
}

const SeatCandidate* find_largest_passenger_candidate(const std::vector<SeatCandidate>& src) {
    if (src.empty()) return nullptr;
    const SeatCandidate* best = nullptr;
    bool use_manual_roi_filter = false;
    for (const auto& cand : src) {
        if (cand.is_passenger && cand.seat_roi_filter_enabled) {
            use_manual_roi_filter = true;
            break;
        }
    }
    for (const auto& cand : src) {
        if (!cand.is_passenger) continue;
        if (use_manual_roi_filter) {
            if (candidate_is_better_for_roi_filter(cand, best)) {
                best = &cand;
            }
            continue;
        }
        if (!best || cand.rect.area() > best->rect.area() ||
            (cand.rect.area() == best->rect.area() && cand.score > best->score)) {
            best = &cand;
        }
    }
    return best;
}

bool is_primary_face_candidate(const SeatCandidate& cand,
                               const SeatCandidate* front_left_primary,
                               const SeatCandidate* front_right_primary) {
    if (cand.region == SeatRegion::FrontLeft) {
        return front_left_primary && cand.rect == front_left_primary->rect;
    }
    if (cand.region == SeatRegion::FrontRight) {
        return front_right_primary && cand.rect == front_right_primary->rect;
    }
    return false;
}
