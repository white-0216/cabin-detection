#pragma once

#include <optional>
#include <string>
#include <opencv2/opencv.hpp>

struct IRImage {
    cv::Mat ir_raw; // original single-channel IR
    cv::Mat ir_bgr; // contrast-stretched BGR for detection/vis
    explicit operator bool() const { return !ir_bgr.empty(); }
};

// Convert a single-channel IR frame into {raw, contrast-stretched BGR}.
// Returns empty IRImage on failure.
IRImage makeIRPairFromMat(const cv::Mat& ir);

// Load a single-channel IR image; keep raw copy and BGR-normalized version.
// Returns empty IRImage on failure.
IRImage loadIRAsPair(const std::string& ir_path);
