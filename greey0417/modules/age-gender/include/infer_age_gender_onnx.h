#pragma once

#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

struct AgeGenderHeadResult {
    int index{-1};
    std::string label;
    float probability{0.f};
};

struct AgeGenderOnnxResult {
    AgeGenderHeadResult age;
    AgeGenderHeadResult gender;
};

bool infer_age_gender_onnx(const std::string& age_onnx_path,
                           const std::string& gender_onnx_path,
                           const cv::Mat& image,
                           const std::vector<std::string>& age_labels,
                           const std::vector<std::string>& gender_labels,
                           AgeGenderOnnxResult& result,
                           const std::string& save_path = "",
                           cv::Mat* vis_out = nullptr);
