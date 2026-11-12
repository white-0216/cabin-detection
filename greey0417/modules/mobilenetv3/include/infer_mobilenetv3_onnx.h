#pragma once

#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

struct MobilenetV3OnnxResult {
    int index{-1};
    std::string label;
    float probability{0.f};
};

// Core API: run inference with already-loaded image (BGR or grayscale).
bool infer_mobilenetv3_onnx(const std::string& onnx_path,
                            const cv::Mat& bgr_image,
                            const std::vector<std::string>& labels,
                            MobilenetV3OnnxResult& result,
                            const std::string& save_path = "",
                            cv::Mat* vis_out = nullptr);

// Convenience wrapper: load image/labels from disk then run inference.
bool infer_mobilenetv3_onnx_from_path(const std::string& onnx_path,
                                      const std::string& image_path,
                                      const std::string& labels_path,
                                      const std::string& save_path,
                                      MobilenetV3OnnxResult& result);
