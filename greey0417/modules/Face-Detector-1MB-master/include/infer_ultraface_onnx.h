#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "ultraface_types.h"

bool infer_ultraface_onnx(const std::string& onnx_path,
                          const cv::Mat& bgr_image,
                          float conf_th,
                          std::vector<UltraFaceResult>& results,
                          float iou_threshold = 0.3f,
                          int candidate_size = 200,
                          int top_k = -1,
                          const std::string& save_path = "",
                          cv::Mat* vis_out = nullptr);
