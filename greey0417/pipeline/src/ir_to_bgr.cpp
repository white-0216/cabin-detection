#include "ir_to_bgr.h"

#include <filesystem>
#include <vector>
#include <algorithm>

IRImage makeIRPairFromMat(const cv::Mat& ir_input) {
    IRImage out;
    if (ir_input.empty()) return out;

    cv::Mat ir;
    if (ir_input.channels() == 1) {
        ir = ir_input;
    } else {
        cv::cvtColor(ir_input, ir, cv::COLOR_BGR2GRAY);
    }
    if (ir.empty()) return out;
    out.ir_raw = ir.clone();  // keep original depth range for lite-mono preproc

    cv::Mat ir_f;
    ir.convertTo(ir_f, CV_32F);
    cv::Mat flat = ir_f.reshape(1, 1); // 1 x (w*h)
    cv::Mat sorted;
    cv::sort(flat, sorted, cv::SORT_ASCENDING);
    const int total = sorted.cols;
    int idx_lo = static_cast<int>(0.02 * total);
    int idx_hi = static_cast<int>(0.98 * total);
    idx_lo = std::clamp(idx_lo, 0, total - 1);
    idx_hi = std::clamp(idx_hi, 0, total - 1);
    float lo = sorted.at<float>(0, idx_lo);
    float hi = sorted.at<float>(0, idx_hi);
    if (hi - lo < 1e-6f) return out;
    cv::Mat ir_norm;
    ir_f = (ir_f - lo) / (hi - lo);
    cv::min(ir_f, 1.0, ir_f);
    cv::max(ir_f, 0.0, ir_f);
    ir_f.convertTo(ir_norm, CV_8U, 255.0);

    cv::cvtColor(ir_norm, out.ir_bgr, cv::COLOR_GRAY2BGR);
    return out;
}

IRImage loadIRAsPair(const std::string& ir_path) {
    if (!std::filesystem::exists(ir_path)) return IRImage{};
    cv::Mat ir = cv::imread(ir_path, cv::IMREAD_UNCHANGED);
    return makeIRPairFromMat(ir);
}
