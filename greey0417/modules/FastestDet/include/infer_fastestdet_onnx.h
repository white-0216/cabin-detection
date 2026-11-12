#pragma once

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "fastestdet_types.h"

// Core API: ONNX Runtime inference
bool infer_fastestdet_onnx(const std::string& onnx_path,
                           const cv::Mat& bgr_image,
                           const std::vector<std::string>& labels,
                           bool use_int8,
                           float conf_th,
                           std::vector<FastestDet>& results,
                           const std::string& save_path = "",
                           cv::Mat* vis_out = nullptr);

// Convenience wrapper: load image and labels from disk then run.
bool infer_fastestdet_onnx_from_path(const std::string& onnx_path,
                                     const std::string& image_path,
                                     const std::string& labels_path,
                                     bool use_int8,
                                     float conf_th,
                                     std::vector<FastestDet>& results,
                                     const std::string& save_path = "");

