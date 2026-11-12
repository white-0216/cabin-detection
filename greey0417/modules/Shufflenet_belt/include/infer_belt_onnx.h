#pragma once

#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

struct BeltOnnxResult {
    int index{-1};
    std::string label;
    float probability{0.f};
};

// Core API: run inference with already-loaded BGR image and optional labels.
bool infer_belt_onnx(const std::string& onnx_path,
                     const cv::Mat& bgr_image,
                     const std::vector<std::string>& labels,
                     bool use_int8,
                     bool input_is_rgb,
                     BeltOnnxResult& result,
                     const std::string& save_path = "",
                     cv::Mat* vis_out = nullptr);

// Convenience wrapper: load image/labels from disk then run inference.
bool infer_belt_onnx_from_path(const std::string& onnx_path,
                               const std::string& image_path,
                               const std::string& labels_path,
                               bool use_int8,
                               bool input_is_rgb,
                               const std::string& save_path,
                               BeltOnnxResult& result);
