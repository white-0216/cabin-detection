#include "height_estimate.h"
#include "dms_log.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>

#include "pose_depth.h"  // for distanceMm

// ---------------------------------------------------------------------------
// Model constants
// ---------------------------------------------------------------------------

const char* kUpperBodyHeightModelName = "upper_body_ridge_v20260309";
static constexpr UpperBodyHeightRegressionModel kUpperBodyHeightModel{};
static constexpr float kHeightClampMinMm = 1200.f;
static constexpr float kHeightClampMaxMm = 1850.f;

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

HeightOnnxConfig load_height_onnx_config() {
    HeightOnnxConfig cfg;
    cfg.enable = read_env_bool("DMS_ONNX_HEIGHT_ENABLE", cfg.enable);
    cfg.min_valid_edges = std::max(1, read_env_int("DMS_ONNX_HEIGHT_MIN_VALID_EDGES", cfg.min_valid_edges));
    cfg.min_feature_count = std::max(1, read_env_int("DMS_ONNX_HEIGHT_MIN_FEATURES", cfg.min_feature_count));
    cfg.assume_sit = read_env_bool("DMS_ONNX_HEIGHT_ASSUME_SIT", cfg.assume_sit);
    cfg.min_height_mm = std::clamp(read_env_float("DMS_ONNX_HEIGHT_MIN_MM", cfg.min_height_mm),
                                   kHeightClampMinMm, kHeightClampMaxMm);
    cfg.max_height_mm = std::clamp(read_env_float("DMS_ONNX_HEIGHT_MAX_MM", cfg.max_height_mm),
                                   kHeightClampMinMm, kHeightClampMaxMm);
    if (cfg.max_height_mm < cfg.min_height_mm) {
        std::swap(cfg.max_height_mm, cfg.min_height_mm);
    }
    return cfg;
}

// ---------------------------------------------------------------------------
// Validity helpers
// ---------------------------------------------------------------------------

bool is_valid_3d_point(const cv::Point3f& p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) && p.z > 1e-3f;
}

bool is_valid_distance_mm(float d) {
    return std::isfinite(d) && d > 1e-3f;
}

static bool get_joint_distance_3d_mm(const std::vector<cv::Point3f>& kps3d,
                                     int a, int b,
                                     float& out_dist_mm) {
    if (a < 0 || b < 0 || a >= static_cast<int>(kps3d.size()) || b >= static_cast<int>(kps3d.size())) {
        return false;
    }
    const auto& pa = kps3d[a];
    const auto& pb = kps3d[b];
    if (!is_valid_3d_point(pa) || !is_valid_3d_point(pb)) return false;
    float d = distanceMm(pa, pb);
    if (!is_valid_distance_mm(d)) return false;
    out_dist_mm = d;
    return true;
}

static float mean_two_valid(float a, float b) {
    const bool va = is_valid_distance_mm(a);
    const bool vb = is_valid_distance_mm(b);
    if (va && vb) return 0.5f * (a + b);
    if (va) return a;
    if (vb) return b;
    return -1.f;
}

// ---------------------------------------------------------------------------
// estimate_height_from_kps3d
// ---------------------------------------------------------------------------

HeightEstimateResult estimate_height_from_kps3d(const std::vector<cv::Point3f>& kps3d,
                                                const HeightOnnxConfig& cfg) {
    static constexpr std::array<std::array<int, 2>, 10> kHeightLinks = {{
        {3, 5},   // 左耳-左肩
        {4, 6},   // 右耳-右肩
        {5, 7},   // 左肩-左肘
        {6, 8},   // 右肩-右肘
        {7, 9},   // 左肘-左腕
        {8, 10},  // 右肘-右腕
        {5, 11},  // 左肩-左髋
        {6, 12},  // 右肩-右髋
        {5, 6},   // 左肩-右肩
        {11, 12}  // 左髋-右髋
    }};

    HeightEstimateResult out;
    out.total_edges = static_cast<int>(kHeightLinks.size());
    out.adjacent_distances.reserve(kHeightLinks.size());
    if (kps3d.empty()) {
        return out;
    }

    float upper_body_sum = 0.f;
    int valid_edges = 0;
    for (const auto& link : kHeightLinks) {
        JointDistance item;
        item.joint_a = link[0];
        item.joint_b = link[1];
        float d = -1.f;
        if (get_joint_distance_3d_mm(kps3d, item.joint_a, item.joint_b, d)) {
            item.dist_mm = d;
            item.valid = true;
            upper_body_sum += d;
            ++valid_edges;
        }
        out.adjacent_distances.push_back(item);
    }

    out.valid_edges = valid_edges;
    if (valid_edges > 0) {
        out.upper_body_length_mm = upper_body_sum;
    }
    if (out.total_edges > 0) {
        out.confidence = static_cast<float>(valid_edges) / static_cast<float>(out.total_edges);
    }
    if (!cfg.enable || valid_edges < cfg.min_valid_edges) {
        return out;
    }

    float ear_sh_l = -1.f;
    float ear_sh_r = -1.f;
    float upper_arm_l = -1.f;
    float upper_arm_r = -1.f;
    float lower_arm_l = -1.f;
    float lower_arm_r = -1.f;
    float sh_hip_l = -1.f;
    float sh_hip_r = -1.f;
    float shoulder_width = -1.f;
    float hip_width = -1.f;

    (void)get_joint_distance_3d_mm(kps3d, 3, 5, ear_sh_l);
    (void)get_joint_distance_3d_mm(kps3d, 4, 6, ear_sh_r);
    (void)get_joint_distance_3d_mm(kps3d, 5, 7, upper_arm_l);
    (void)get_joint_distance_3d_mm(kps3d, 6, 8, upper_arm_r);
    (void)get_joint_distance_3d_mm(kps3d, 7, 9, lower_arm_l);
    (void)get_joint_distance_3d_mm(kps3d, 8, 10, lower_arm_r);
    (void)get_joint_distance_3d_mm(kps3d, 5, 11, sh_hip_l);
    (void)get_joint_distance_3d_mm(kps3d, 6, 12, sh_hip_r);
    (void)get_joint_distance_3d_mm(kps3d, 5, 6, shoulder_width);
    (void)get_joint_distance_3d_mm(kps3d, 11, 12, hip_width);

    float ear_to_shoulder_mean = mean_two_valid(ear_sh_l, ear_sh_r);
    float upper_arm_mean = mean_two_valid(upper_arm_l, upper_arm_r);
    float lower_arm_mean = mean_two_valid(lower_arm_l, lower_arm_r);
    float torso_mean = mean_two_valid(sh_hip_l, sh_hip_r);

    int valid_geom_features = 0;
    auto count_if_valid = [&](float v) {
        if (is_valid_distance_mm(v)) ++valid_geom_features;
    };
    count_if_valid(ear_to_shoulder_mean);
    count_if_valid(shoulder_width);
    count_if_valid(upper_arm_mean);
    count_if_valid(lower_arm_mean);
    count_if_valid(torso_mean);
    count_if_valid(hip_width);
    if (valid_geom_features < cfg.min_feature_count) {
        return out;
    }

    auto use_or_impute = [](float value, float impute_value) {
        return is_valid_distance_mm(value) ? value : impute_value;
    };
    const float is_sit = cfg.assume_sit ? 1.f : 0.f;
    const float height =
        kUpperBodyHeightModel.intercept_mm +
        kUpperBodyHeightModel.coef_ear_to_shoulder_mean_mm *
            use_or_impute(ear_to_shoulder_mean, kUpperBodyHeightModel.impute_ear_to_shoulder_mean_mm) +
        kUpperBodyHeightModel.coef_shoulder_width_mm *
            use_or_impute(shoulder_width, kUpperBodyHeightModel.impute_shoulder_width_mm) +
        kUpperBodyHeightModel.coef_upper_arm_mean_mm *
            use_or_impute(upper_arm_mean, kUpperBodyHeightModel.impute_upper_arm_mean_mm) +
        kUpperBodyHeightModel.coef_lower_arm_mean_mm *
            use_or_impute(lower_arm_mean, kUpperBodyHeightModel.impute_lower_arm_mean_mm) +
        kUpperBodyHeightModel.coef_torso_mean_mm *
            use_or_impute(torso_mean, kUpperBodyHeightModel.impute_torso_mean_mm) +
        kUpperBodyHeightModel.coef_hip_width_mm *
            use_or_impute(hip_width, kUpperBodyHeightModel.impute_hip_width_mm) +
        kUpperBodyHeightModel.coef_is_sit * is_sit;
    if (!std::isfinite(height)) {
        return out;
    }

    out.height_mm_unclamped = height;
    out.height_mm = std::clamp(height, cfg.min_height_mm, cfg.max_height_mm);
    const float edge_conf = static_cast<float>(valid_edges) / static_cast<float>(out.total_edges);
    const float feature_conf = static_cast<float>(valid_geom_features) / 6.0f;
    out.confidence = std::clamp(0.5f * edge_conf + 0.5f * feature_conf, 0.0f, 1.0f);
    return out;
}

// ---------------------------------------------------------------------------
// select_preferred_height
// ---------------------------------------------------------------------------

bool select_preferred_height(const PersonResult& r,
                             float& out_height_mm,
                             float& out_conf,
                             bool& out_from_est) {
    out_height_mm = -1.f;
    out_conf = 0.f;
    out_from_est = false;
    if (is_valid_distance_mm(r.height_mm_est)) {
        out_height_mm = r.height_mm_est;
        out_conf = std::clamp(r.height_conf_est, 0.f, 1.f);
        out_from_est = true;
        return true;
    }
    if (is_valid_distance_mm(r.height_mm)) {
        out_height_mm = r.height_mm;
        out_conf = std::clamp(r.height_conf, 0.f, 1.f);
        out_from_est = false;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// joint_name_cn / format_joint_distances_for_log
// ---------------------------------------------------------------------------

std::string joint_name_cn(int idx) {
    switch (idx) {
        case 0: return "鼻子";
        case 1: return "左眼";
        case 2: return "右眼";
        case 3: return "左耳";
        case 4: return "右耳";
        case 5: return "左肩";
        case 6: return "右肩";
        case 7: return "左肘";
        case 8: return "右肘";
        case 9: return "左腕";
        case 10: return "右腕";
        case 11: return "左髋";
        case 12: return "右髋";
        case 13: return "左膝";
        case 14: return "右膝";
        case 15: return "左踝";
        case 16: return "右踝";
        default: return "关节" + std::to_string(idx);
    }
}

std::string format_joint_distances_for_log(const std::vector<JointDistance>& edges) {
    if (edges.empty()) return "none";
    std::string out;
    out.reserve(edges.size() * 28);
    bool first = true;
    for (const auto& e : edges) {
        if (!first) out += ",";
        first = false;
        const std::string a_name = joint_name_cn(e.joint_a);
        const std::string b_name = joint_name_cn(e.joint_b);
        if (e.valid && is_valid_distance_mm(e.dist_mm)) {
            out += cv::format("%s-%s:%.1f", a_name.c_str(), b_name.c_str(), e.dist_mm);
        } else {
            out += a_name + "-" + b_name + ":N/A";
        }
    }
    return out;
}
