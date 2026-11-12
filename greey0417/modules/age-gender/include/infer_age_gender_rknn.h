#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

struct AgeGenderRknnHeadResult {
    int index{-1};
    std::string label;
    float probability{0.f};
};

struct AgeGenderRknnResult {
    AgeGenderRknnHeadResult age;
    AgeGenderRknnHeadResult gender;
};

bool infer_age_gender_rknn(const std::string& age_model_path,
                           const std::string& gender_model_path,
                           const cv::Mat& image,
                           const std::vector<std::string>& age_labels,
                           const std::vector<std::string>& gender_labels,
                           const char* target,
                           AgeGenderRknnResult& result);
