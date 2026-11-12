#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

struct MobilenetV3Result {
    int index = -1;
    std::string label;
    float probability = 0.f;
};

// Run inference with an already loaded image (BGR or grayscale).
bool infer_mobilenetv3_rknn(const std::string& model_path,
                            const cv::Mat& bgr_image,
                            const std::vector<std::string>& labels,
                            const char* target,
                            MobilenetV3Result& result);

// Convenience overload that reads image/labels from disk.
bool infer_mobilenetv3_rknn_from_path(const std::string& model_path,
                                      const std::string& image_path,
                                      const std::string& labels_path,
                                      const char* target,
                                      MobilenetV3Result& result);
