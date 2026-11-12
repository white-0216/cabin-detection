#pragma once

#include <opencv2/opencv.hpp>

struct UltraFaceResult {
    cv::Rect bbox;
    float score{0.f};
    int label_id{1};
};
