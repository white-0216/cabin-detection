#pragma once

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "config_env.h"
#include "detection.h"

struct HeightOnnxConfig {
    bool enable{true};
    int min_valid_edges{4};
    int min_feature_count{4};
    bool assume_sit{true};
    float min_height_mm{1200.f};
    float max_height_mm{1850.f};
};

struct HeightEstimateResult {
    std::vector<JointDistance> adjacent_distances;
    float upper_body_length_mm{-1.f};
    float height_mm{-1.f};
    float height_mm_unclamped{-1.f};
    float confidence{0.f};
    int valid_edges{0};
    int total_edges{0};
};

struct UpperBodyHeightRegressionModel {
    float intercept_mm{1704.181637782804f};
    float coef_ear_to_shoulder_mean_mm{0.006613650650321008f};
    float coef_shoulder_width_mm{-0.08705545876127982f};
    float coef_upper_arm_mean_mm{0.14614807725979026f};
    float coef_lower_arm_mean_mm{0.020795012509420244f};
    float coef_torso_mean_mm{0.13162849943773802f};
    float coef_hip_width_mm{-0.03161300104927477f};
    float coef_is_sit{22.855714375632836f};
    float impute_ear_to_shoulder_mean_mm{351.06f};
    float impute_shoulder_width_mm{354.104f};
    float impute_upper_arm_mean_mm{255.476f};
    float impute_lower_arm_mean_mm{233.1435f};
    float impute_torso_mean_mm{497.21325f};
    float impute_hip_width_mm{213.6f};
};

extern const char* kUpperBodyHeightModelName;

HeightOnnxConfig load_height_onnx_config();
bool is_valid_3d_point(const cv::Point3f& p);
bool is_valid_distance_mm(float d);
HeightEstimateResult estimate_height_from_kps3d(const std::vector<cv::Point3f>& kps3d, const HeightOnnxConfig& cfg);
bool select_preferred_height(const PersonResult& r, float& best_mm, float& best_conf, bool& from_est);
std::string joint_name_cn(int idx);
std::string format_joint_distances_for_log(const std::vector<JointDistance>& edges);
