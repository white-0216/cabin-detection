#include "behavior_eval.h"
#include "dms_log.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "pose_angle.h"

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

cv::Rect norm_rect_to_image(const cv::Rect2f& norm, const cv::Size& size) {
    int x1 = static_cast<int>(std::floor(norm.x * size.width));
    int y1 = static_cast<int>(std::floor(norm.y * size.height));
    int x2 = static_cast<int>(std::ceil((norm.x + norm.width) * size.width));
    int y2 = static_cast<int>(std::ceil((norm.y + norm.height) * size.height));
    x1 = std::clamp(x1, 0, size.width);
    y1 = std::clamp(y1, 0, size.height);
    x2 = std::clamp(x2, 0, size.width);
    y2 = std::clamp(y2, 0, size.height);
    if (x2 <= x1 || y2 <= y1) return cv::Rect();
    return cv::Rect(x1, y1, x2 - x1, y2 - y1);
}

std::vector<cv::Point2f> norm_polygon_to_image(const std::vector<cv::Point2f>& norm_poly,
                                               const cv::Size& size) {
    std::vector<cv::Point2f> out;
    out.reserve(norm_poly.size());
    const float width = std::max(1, size.width);
    const float height = std::max(1, size.height);
    for (const auto& p : norm_poly) {
        out.emplace_back(std::clamp(p.x * width, 0.f, width - 1.f),
                         std::clamp(p.y * height, 0.f, height - 1.f));
    }
    return out;
}

bool point_in_rect(const cv::Point2f& p, const cv::Rect& r) {
    return p.x >= r.x && p.x < (r.x + r.width) && p.y >= r.y && p.y < (r.y + r.height);
}

bool point_in_polygon(const cv::Point2f& p, const std::vector<cv::Point2f>& poly) {
    return poly.size() >= 3 && cv::pointPolygonTest(poly, p, false) >= 0.0;
}

std::vector<cv::Point> polygon_to_draw_points(const std::vector<cv::Point2f>& poly) {
    std::vector<cv::Point> out;
    out.reserve(poly.size());
    for (const auto& p : poly) {
        out.emplace_back(cvRound(p.x), cvRound(p.y));
    }
    return out;
}

float rect_iou(const cv::Rect& a, const cv::Rect& b) {
    cv::Rect inter = a & b;
    if (inter.area() <= 0) return 0.f;
    float ua = static_cast<float>(a.area() + b.area() - inter.area());
    if (ua <= 1e-6f) return 0.f;
    return static_cast<float>(inter.area()) / ua;
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

BehaviorOnnxConfig load_behavior_onnx_config() {
    BehaviorOnnxConfig cfg;
    cfg.enable = read_env_bool("DMS_ONNX_BEHAVIOR_ENABLE", true);
    cfg.use_dashboard_roi = read_env_bool("DMS_ONNX_USE_DASHBOARD_ROI", false);
    std::vector<cv::Point2f> env_poly;
    if (parse_norm_polygon_env("DMS_ONNX_DASHBOARD_ROI_QUAD", env_poly) ||
        parse_norm_polygon_env("DMS_ONNX_DASHBOARD_ROI_POLYGON", env_poly)) {
        cfg.use_dashboard_roi = true;
        cfg.dashboard_roi_polygon_norm = sanitize_norm_polygon(env_poly);
    }
    cv::Rect2f env_roi;
    if (parse_norm_rect_env("DMS_ONNX_DASHBOARD_ROI", env_roi)) {
        cfg.use_dashboard_roi = true;
        cfg.dashboard_roi_norm = env_roi;
    }

    cfg.foot_score_threshold = read_env_float("DMS_ONNX_FOOT_SCORE_THR", cfg.foot_score_threshold);
    cfg.head_score_threshold = read_env_float("DMS_ONNX_HEAD_SCORE_THR", cfg.head_score_threshold);
    cfg.knee_over_hip_norm = read_env_float("DMS_ONNX_FOOT_KNEE_OVER_HIP_NORM", cfg.knee_over_hip_norm);
    cfg.ankle_lift_norm = read_env_float("DMS_ONNX_FOOT_LIFT_NORM", cfg.ankle_lift_norm);
    cfg.ankle_forward_norm = read_env_float("DMS_ONNX_FOOT_FORWARD_NORM", cfg.ankle_forward_norm);
    cfg.ankle_forward_abs_norm = read_env_float("DMS_ONNX_FOOT_FORWARD_ABS_NORM", cfg.ankle_forward_abs_norm);
    cfg.knee_low_deg = read_env_float("DMS_ONNX_FOOT_KNEE_LOW_DEG", cfg.knee_low_deg);
    cfg.knee_high_deg = read_env_float("DMS_ONNX_FOOT_KNEE_HIGH_DEG", cfg.knee_high_deg);
    cfg.head_lean_low_deg = read_env_float("DMS_ONNX_HEAD_LEAN_LOW_DEG", cfg.head_lean_low_deg);
    cfg.head_lean_high_deg = read_env_float("DMS_ONNX_HEAD_LEAN_HIGH_DEG", cfg.head_lean_high_deg);
    cfg.head_forward_norm = read_env_float("DMS_ONNX_HEAD_FORWARD_NORM", cfg.head_forward_norm);
    cfg.bend_upright_deg = read_env_float("DMS_ONNX_HEAD_BEND_UPRIGHT_DEG", cfg.bend_upright_deg);
    cfg.bend_bent_deg = read_env_float("DMS_ONNX_HEAD_BEND_BENT_DEG", cfg.bend_bent_deg);
    cfg.confirm_frames = std::max(1, read_env_int("DMS_ONNX_BEHAVIOR_CONFIRM", cfg.confirm_frames));
    cfg.recover_frames = std::max(0, read_env_int("DMS_ONNX_BEHAVIOR_RECOVER", cfg.recover_frames));
    cfg.track_ttl_frames = std::max(1, read_env_int("DMS_ONNX_BEHAVIOR_TRACK_TTL", cfg.track_ttl_frames));
    cfg.match_iou_threshold = read_env_float("DMS_ONNX_BEHAVIOR_MATCH_IOU", cfg.match_iou_threshold);
    cfg.match_iou_threshold = std::clamp(cfg.match_iou_threshold, 0.05f, 0.95f);

    return cfg;
}

// ---------------------------------------------------------------------------
// Track management
// ---------------------------------------------------------------------------

void cleanup_behavior_tracks(std::vector<BehaviorTrackState>& tracks, int frame_id,
                             const BehaviorOnnxConfig& cfg) {
    tracks.erase(
        std::remove_if(tracks.begin(), tracks.end(),
            [&](const BehaviorTrackState& t) {
                return (frame_id - t.last_seen_frame) > cfg.track_ttl_frames;
            }),
        tracks.end());
}

static BehaviorTrackState& match_or_create_track(std::vector<BehaviorTrackState>& tracks,
                                                  int frame_id,
                                                  int& next_track_id,
                                                  const cv::Rect& bbox,
                                                  const BehaviorOnnxConfig& cfg) {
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

    BehaviorTrackState t;
    t.id = next_track_id++;
    t.bbox = bbox;
    t.last_seen_frame = frame_id;
    tracks.push_back(t);
    return tracks.back();
}

// ---------------------------------------------------------------------------
// Hysteresis
// ---------------------------------------------------------------------------

void update_hysteresis(bool raw,
                       int confirm_frames,
                       int recover_frames,
                       int& confirm_count,
                       int& recover_count,
                       bool& stable_state) {
    if (raw) {
        confirm_count = std::min(confirm_count + 1, confirm_frames + 30);
        recover_count = 0;
    } else {
        confirm_count = std::max(confirm_count - 1, 0);
        recover_count = std::min(recover_count + 1, recover_frames + 30);
    }
    if (!stable_state && confirm_count >= confirm_frames) {
        stable_state = true;
    } else if (stable_state && confirm_count <= recover_frames) {
        stable_state = false;
    }
}

// Internal helper matching original code structure
static void update_hysteresis_internal(bool raw,
                                        int& counter,
                                        bool& active,
                                        const BehaviorOnnxConfig& cfg) {
    if (raw) {
        counter = std::min(counter + 1, cfg.confirm_frames + cfg.track_ttl_frames);
    } else {
        counter = std::max(counter - 1, 0);
    }
    if (!active && counter >= cfg.confirm_frames) {
        active = true;
    } else if (active && counter <= cfg.recover_frames) {
        active = false;
    }
}

// ---------------------------------------------------------------------------
// Angle helpers
// ---------------------------------------------------------------------------

static bool is_finite_point(const cv::Point2f& p) {
    return std::isfinite(p.x) && std::isfinite(p.y);
}

static bool get_kp(const std::vector<cv::Point2f>& kps, int idx, cv::Point2f& p) {
    if (idx < 0 || idx >= static_cast<int>(kps.size())) return false;
    if (!is_finite_point(kps[idx])) return false;
    p = kps[idx];
    return true;
}

static bool compute_angle_deg(const cv::Point2f& a,
                               const cv::Point2f& b,
                               const cv::Point2f& c,
                               float& out_angle) {
    if (!is_finite_point(a) || !is_finite_point(b) || !is_finite_point(c)) return false;
    cv::Point2f ba = a - b;
    cv::Point2f bc = c - b;
    float nba = std::hypot(ba.x, ba.y);
    float nbc = std::hypot(bc.x, bc.y);
    if (nba <= 1e-3f || nbc <= 1e-3f) return false;
    float cosv = (ba.x * bc.x + ba.y * bc.y) / (nba * nbc);
    cosv = std::clamp(cosv, -1.0f, 1.0f);
    float ang = std::acos(cosv) * 180.0f / static_cast<float>(CV_PI);
    if (!std::isfinite(ang)) return false;
    out_angle = ang;
    return true;
}

static bool get_joint_angle(const std::vector<JointAngle>& angles,
                             int a, int b, int c,
                             float& out_angle) {
    for (const auto& item : angles) {
        if (!item.valid || item.joint_b != b) continue;
        if ((item.joint_a == a && item.joint_c == c) ||
            (item.joint_a == c && item.joint_c == a)) {
            out_angle = item.angle_deg;
            return true;
        }
    }
    return false;
}

static float clamp01(float v) {
    return std::max(0.0f, std::min(1.0f, v));
}

// ---------------------------------------------------------------------------
// evaluate_behavior
// ---------------------------------------------------------------------------

BehaviorEvalResult evaluate_behavior(const PersonResult& r,
                                     const cv::Size& image_size,
                                     const BehaviorOnnxConfig& cfg) {
    BehaviorEvalResult out;
    if (!cfg.enable) {
        return out;
    }
    if (r.kps2d.size() < 17 || r.det.bbox.width <= 0 || r.det.bbox.height <= 0) {
        return out;
    }

    const float box_w = static_cast<float>(std::max(1, r.det.bbox.width));
    const float box_h = static_cast<float>(std::max(1, r.det.bbox.height));

    cv::Point2f nose, l_sh, r_sh, l_hip, r_hip, l_knee, r_knee, l_ank, r_ank;
    bool has_nose = get_kp(r.kps2d, 0, nose);
    bool has_l_sh = get_kp(r.kps2d, 5, l_sh);
    bool has_r_sh = get_kp(r.kps2d, 6, r_sh);
    bool has_l_hip = get_kp(r.kps2d, 11, l_hip);
    bool has_r_hip = get_kp(r.kps2d, 12, r_hip);
    bool has_l_knee = get_kp(r.kps2d, 13, l_knee);
    bool has_r_knee = get_kp(r.kps2d, 14, r_knee);
    bool has_l_ank = get_kp(r.kps2d, 15, l_ank);
    bool has_r_ank = get_kp(r.kps2d, 16, r_ank);

    cv::Point2f hip_c(static_cast<float>(r.det.bbox.x + r.det.bbox.width / 2.0),
                      static_cast<float>(r.det.bbox.y + r.det.bbox.height / 2.0));
    if (has_l_hip && has_r_hip) {
        hip_c = (l_hip + r_hip) * 0.5f;
    } else if (has_l_hip) {
        hip_c = l_hip;
    } else if (has_r_hip) {
        hip_c = r_hip;
    }

    cv::Point2f shoulder_c(static_cast<float>(r.det.bbox.x + r.det.bbox.width / 2.0),
                           static_cast<float>(r.det.bbox.y + r.det.bbox.height * 0.35));
    bool has_shoulder_c = false;
    if (has_l_sh && has_r_sh) {
        shoulder_c = (l_sh + r_sh) * 0.5f;
        has_shoulder_c = true;
    } else if (has_l_sh) {
        shoulder_c = l_sh;
        has_shoulder_c = true;
    } else if (has_r_sh) {
        shoulder_c = r_sh;
        has_shoulder_c = true;
    }

    float forward_sign = 1.f;
    if (has_nose) {
        forward_sign = (nose.x >= hip_c.x) ? 1.f : -1.f;
    }

    std::vector<cv::Point2f> dashboard_roi;
    if (cfg.use_dashboard_roi) {
        if (!cfg.dashboard_roi_polygon_norm.empty()) {
            dashboard_roi = norm_polygon_to_image(cfg.dashboard_roi_polygon_norm, image_size);
        } else {
            cv::Rect dashboard_roi_rect = norm_rect_to_image(cfg.dashboard_roi_norm, image_size);
            if (dashboard_roi_rect.area() > 0) {
                dashboard_roi = rect_to_polygon_image(dashboard_roi_rect);
            }
        }
    }

    struct FootLegEval {
        float score{0.f};
        float raise_score{0.f};
        float knee_over_hip_score{0.f};
        float ankle_over_hip_score{0.f};
        float forward_score{0.f};
        float knee_forward_score{0.f};
        float ankle_forward_score{0.f};
        float hka_score{0.f};
        bool ankle_visible{false};
        bool ankle_in_roi{false};
        bool raw{false};
    };

    const float knee_over_hip_den = std::max(cfg.knee_over_hip_norm * box_h, 1e-3f);
    const float ankle_lift_den = std::max(cfg.ankle_lift_norm * box_h, 1e-3f);
    const float leg_forward_den = std::max(cfg.ankle_forward_norm * box_w, 1e-3f);
    const float leg_forward_abs_den = std::max(cfg.ankle_forward_abs_norm * box_w, 1e-3f);

    auto compute_forward_score = [&](const cv::Point2f& hip, const cv::Point2f& joint) {
        float signed_forward = clamp01(((joint.x - hip.x) * forward_sign) / leg_forward_den);
        float abs_forward = clamp01(std::abs(joint.x - hip.x) / leg_forward_abs_den);
        return std::max(signed_forward, abs_forward);
    };

    auto evaluate_leg = [&](const cv::Point2f& hip, bool has_hip,
                            const cv::Point2f& knee, bool has_knee,
                            const cv::Point2f& ank, bool has_ank,
                            int hip_idx, int knee_idx, int ankle_idx) {
        FootLegEval leg;
        leg.ankle_visible = has_ank;

        if (has_hip && has_knee) {
            leg.knee_over_hip_score = clamp01((hip.y - knee.y) / knee_over_hip_den);
            leg.knee_forward_score = compute_forward_score(hip, knee);
        }
        if (has_hip && has_ank) {
            leg.ankle_over_hip_score = clamp01((hip.y - ank.y) / ankle_lift_den);
            leg.ankle_forward_score = compute_forward_score(hip, ank);
        }
        leg.raise_score = std::max(leg.knee_over_hip_score, leg.ankle_over_hip_score);
        leg.forward_score = std::max(leg.knee_forward_score, leg.ankle_forward_score);

        float hka_angle = 0.f;
        if (get_joint_angle(r.pose_angles, hip_idx, knee_idx, ankle_idx, hka_angle) ||
            (has_hip && has_knee && has_ank && compute_angle_deg(hip, knee, ank, hka_angle))) {
            float knee_range = std::max(cfg.knee_high_deg - cfg.knee_low_deg, 1e-3f);
            leg.hka_score = clamp01((hka_angle - cfg.knee_low_deg) / knee_range);
        }

        if (cfg.use_dashboard_roi && dashboard_roi.size() >= 3 && has_ank) {
            leg.ankle_in_roi = point_in_polygon(ank, dashboard_roi);
        }

        leg.score = clamp01(
            0.40f * leg.raise_score +
            0.20f * leg.forward_score +
            0.20f * leg.hka_score +
            (leg.ankle_visible ? 0.15f : 0.0f) +
            (leg.ankle_in_roi ? 0.05f : 0.0f));

        const bool has_raise_signal = leg.raise_score >= 0.18f;
        const bool has_forward_signal = leg.forward_score >= 0.22f;
        const bool has_hka_signal = leg.hka_score >= 0.15f;
        const bool strong_knee_only_fallback =
            !leg.ankle_visible &&
            leg.knee_over_hip_score >= 0.70f &&
            leg.knee_forward_score >= 0.35f;
        const bool ankle_visible_path =
            leg.ankle_visible &&
            (has_raise_signal || has_forward_signal || leg.ankle_in_roi) &&
            (has_hka_signal || leg.raise_score >= 0.45f || leg.ankle_in_roi);

        leg.raw = (leg.score >= cfg.foot_score_threshold) &&
                  (ankle_visible_path || strong_knee_only_fallback);
        return leg;
    };

    const FootLegEval left_leg = evaluate_leg(l_hip, has_l_hip, l_knee, has_l_knee, l_ank, has_l_ank, 11, 13, 15);
    const FootLegEval right_leg = evaluate_leg(r_hip, has_r_hip, r_knee, has_r_knee, r_ank, has_r_ank, 12, 14, 16);

    out.foot_left_score = left_leg.score;
    out.foot_right_score = right_leg.score;
    out.foot_left_ankle_visible = left_leg.ankle_visible;
    out.foot_right_ankle_visible = right_leg.ankle_visible;
    out.foot_score = std::max(left_leg.score, right_leg.score);
    out.foot_raw = left_leg.raw || right_leg.raw;

    float head_sum = 0.f;
    float head_w = 0.f;
    bool has_lean = false;
    if (has_shoulder_c && (has_l_hip || has_r_hip)) {
        const float dx = std::abs(shoulder_c.x - hip_c.x);
        const float dy = std::abs(shoulder_c.y - hip_c.y);
        const float lean_deg = std::atan2(dx, std::max(dy, 1e-3f)) * 180.0f / static_cast<float>(CV_PI);
        float lean_score = clamp01((lean_deg - cfg.head_lean_low_deg) / (cfg.head_lean_high_deg - cfg.head_lean_low_deg));
        head_sum += lean_score * 0.35f;
        head_w += 0.35f;
        has_lean = true;
    }

    bool has_head_forward = false;
    if (has_nose && has_shoulder_c) {
        float head_forward = clamp01(((nose.x - shoulder_c.x) * forward_sign) / (cfg.head_forward_norm * box_w));
        head_sum += head_forward * 0.30f;
        head_w += 0.30f;
        has_head_forward = true;
    }

    bool has_bend = false;
    float bend_angle = 0.f;
    float bend_min = std::numeric_limits<float>::max();
    if (get_joint_angle(r.pose_angles, 5, 11, 13, bend_angle) ||
        (has_l_sh && has_l_hip && has_l_knee && compute_angle_deg(l_sh, l_hip, l_knee, bend_angle))) {
        bend_min = std::min(bend_min, bend_angle);
        has_bend = true;
    }
    if (get_joint_angle(r.pose_angles, 6, 12, 14, bend_angle) ||
        (has_r_sh && has_r_hip && has_r_knee && compute_angle_deg(r_sh, r_hip, r_knee, bend_angle))) {
        bend_min = std::min(bend_min, bend_angle);
        has_bend = true;
    }
    if (has_bend) {
        float bend_score = clamp01((cfg.bend_upright_deg - bend_min) / (cfg.bend_upright_deg - cfg.bend_bent_deg));
        head_sum += bend_score * 0.35f;
        head_w += 0.35f;
    }

    if (cfg.use_dashboard_roi && dashboard_roi.size() >= 3 && has_nose) {
        head_sum += (point_in_polygon(nose, dashboard_roi) ? 1.0f : 0.0f) * 0.25f;
        head_w += 0.25f;
    }

    if (head_w > 1e-6f) {
        out.head_score = head_sum / head_w;
    }
    out.head_raw = has_nose && (has_lean || has_bend || has_head_forward) &&
                   (out.head_score >= cfg.head_score_threshold);
    return out;
}
