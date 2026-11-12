#pragma once

#include <array>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

struct MtcnnFaceResult {
    cv::Rect bbox;
    float score{0.f};
    std::array<cv::Point2f, 5> landmarks{};
};

bool infer_mtcnn_onnx(const std::string& model_hint,
                      const cv::Mat& bgr_image,
                      float conf_th,
                      std::vector<MtcnnFaceResult>& results,
                      float iou_threshold = 0.3f,
                      int min_face_size = 20,
                      const std::string& save_path = "",
                      cv::Mat* vis_out = nullptr);
