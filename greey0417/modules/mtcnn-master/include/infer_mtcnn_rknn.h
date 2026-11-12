#pragma once

#include "infer_mtcnn_onnx.h"

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

bool infer_mtcnn_rknn(const std::string& model_hint,
                      const cv::Mat& bgr_image,
                      float conf_th,
                      std::vector<MtcnnFaceResult>& results,
                      const char* target = nullptr,
                      float iou_threshold = 0.3f,
                      int min_face_size = 20,
                      const std::string& save_path = "",
                      cv::Mat* vis_out = nullptr);
