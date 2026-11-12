#include "../../common/onnx_cpu_options.h"
#include "infer_lite_mono_onnx.h"

#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <vector>

namespace {

constexpr double kQuantileLow = 0.02;
constexpr double kQuantileHigh = 0.98;

int find_hist_bin_for_rank(const uint32_t* hist, size_t bins, size_t rank) {
    size_t acc = 0;
    for (size_t i = 0; i < bins; ++i) {
        acc += hist[i];
        if (acc > rank) return static_cast<int>(i);
    }
    return static_cast<int>(bins > 0 ? bins - 1 : 0);
}

void percentile_2_98_u8(const cv::Mat& in, float& lo, float& hi) {
    std::array<uint32_t, 256> hist{};
    size_t total = 0;
    for (int y = 0; y < in.rows; ++y) {
        const uint8_t* row = in.ptr<uint8_t>(y);
        for (int x = 0; x < in.cols; ++x) {
            ++hist[row[x]];
        }
        total += static_cast<size_t>(in.cols);
    }
    if (total == 0) {
        lo = 0.f;
        hi = 1.f;
        return;
    }
    const size_t rank_lo = static_cast<size_t>(kQuantileLow * static_cast<double>(total - 1));
    const size_t rank_hi = static_cast<size_t>(kQuantileHigh * static_cast<double>(total - 1));
    lo = static_cast<float>(find_hist_bin_for_rank(hist.data(), hist.size(), rank_lo));
    hi = static_cast<float>(find_hist_bin_for_rank(hist.data(), hist.size(), rank_hi));
}

void percentile_2_98_u16(const cv::Mat& in, float& lo, float& hi) {
    static thread_local std::vector<uint32_t> hist(65536);
    std::fill(hist.begin(), hist.end(), 0u);

    size_t total = 0;
    for (int y = 0; y < in.rows; ++y) {
        const uint16_t* row = in.ptr<uint16_t>(y);
        for (int x = 0; x < in.cols; ++x) {
            ++hist[row[x]];
        }
        total += static_cast<size_t>(in.cols);
    }
    if (total == 0) {
        lo = 0.f;
        hi = 1.f;
        return;
    }
    const size_t rank_lo = static_cast<size_t>(kQuantileLow * static_cast<double>(total - 1));
    const size_t rank_hi = static_cast<size_t>(kQuantileHigh * static_cast<double>(total - 1));
    lo = static_cast<float>(find_hist_bin_for_rank(hist.data(), hist.size(), rank_lo));
    hi = static_cast<float>(find_hist_bin_for_rank(hist.data(), hist.size(), rank_hi));
}

void percentile_2_98_f32_hist(const cv::Mat& in, float& lo, float& hi) {
    CV_Assert(in.type() == CV_32F);
    double minv = 0.0;
    double maxv = 0.0;
    cv::minMaxLoc(in, &minv, &maxv);
    if (maxv <= minv + 1e-12) {
        lo = static_cast<float>(minv);
        hi = static_cast<float>(maxv);
        return;
    }

    constexpr int kBins = 2048;
    std::array<uint32_t, kBins> hist{};
    const float minf = static_cast<float>(minv);
    const float maxf = static_cast<float>(maxv);
    const float scale = static_cast<float>(kBins - 1) / (maxf - minf);

    size_t total = 0;
    for (int y = 0; y < in.rows; ++y) {
        const float* row = in.ptr<float>(y);
        for (int x = 0; x < in.cols; ++x) {
            int bin = static_cast<int>((row[x] - minf) * scale);
            bin = std::max(0, std::min(kBins - 1, bin));
            ++hist[static_cast<size_t>(bin)];
        }
        total += static_cast<size_t>(in.cols);
    }
    if (total == 0) {
        lo = 0.f;
        hi = 1.f;
        return;
    }

    const size_t rank_lo = static_cast<size_t>(kQuantileLow * static_cast<double>(total - 1));
    const size_t rank_hi = static_cast<size_t>(kQuantileHigh * static_cast<double>(total - 1));
    const int bin_lo = find_hist_bin_for_rank(hist.data(), hist.size(), rank_lo);
    const int bin_hi = find_hist_bin_for_rank(hist.data(), hist.size(), rank_hi);
    const float inv_scale = (maxf - minf) / static_cast<float>(kBins - 1);
    lo = minf + static_cast<float>(bin_lo) * inv_scale;
    hi = minf + static_cast<float>(bin_hi) * inv_scale;
}

void percentile_2_98(const cv::Mat& gray, float& lo, float& hi) {
    if (gray.empty()) {
        lo = 0.f;
        hi = 1.f;
        return;
    }
    switch (gray.type()) {
        case CV_8UC1:
            percentile_2_98_u8(gray, lo, hi);
            return;
        case CV_16UC1:
            percentile_2_98_u16(gray, lo, hi);
            return;
        case CV_32FC1:
            percentile_2_98_f32_hist(gray, lo, hi);
            return;
        default:
            break;
    }
    cv::Mat gray_f;
    gray.convertTo(gray_f, CV_32F);
    percentile_2_98_f32_hist(gray_f, lo, hi);
}

cv::Mat preprocess_ir_norm(const cv::Mat& ir_raw, const cv::Size& in_size) {
    if (ir_raw.empty() || in_size.width <= 0 || in_size.height <= 0) {
        return cv::Mat();
    }

    cv::Mat gray;
    if (ir_raw.channels() == 1) {
        gray = ir_raw;
    } else {
        cv::cvtColor(ir_raw, gray, cv::COLOR_BGR2GRAY);
    }

    cv::Mat gray_resized;
    cv::resize(gray, gray_resized, in_size, 0, 0, cv::INTER_LINEAR);

    float lo = 0.f;
    float hi = 1.f;
    percentile_2_98(gray_resized, lo, hi);
    if (hi <= lo + 1e-6f) {
        lo = 0.f;
        hi = 1.f;
    }

    const double scale_u8 = 255.0 / static_cast<double>(hi - lo);
    const double shift_u8 = -static_cast<double>(lo) * scale_u8;

    cv::Mat ir_u8;
    gray_resized.convertTo(ir_u8, CV_8U, scale_u8, shift_u8);
    cv::Mat resized_f32;
    ir_u8.convertTo(resized_f32, CV_32F, 1.0 / 255.0);
    return resized_f32;
}

cv::Mat make_chw_blob_from_norm(const cv::Mat& ir_norm_resized) {
    if (ir_norm_resized.empty()) return cv::Mat();

    cv::Mat norm;
    if (ir_norm_resized.channels() != 1) {
        cv::cvtColor(ir_norm_resized, norm, cv::COLOR_BGR2GRAY);
    } else if (ir_norm_resized.type() == CV_32FC1) {
        norm = ir_norm_resized;
    } else if (ir_norm_resized.type() == CV_8UC1) {
        ir_norm_resized.convertTo(norm, CV_32F, 1.0 / 255.0);
    } else if (ir_norm_resized.type() == CV_16UC1) {
        ir_norm_resized.convertTo(norm, CV_32F, 1.0 / 65535.0);
    } else {
        ir_norm_resized.convertTo(norm, CV_32F);
    }

    cv::min(norm, 1.0f, norm);
    cv::max(norm, 0.0f, norm);
    if (!norm.isContinuous()) {
        norm = norm.clone();
    }

    const size_t plane = static_cast<size_t>(norm.total());
    std::vector<float> chw(3 * plane);
    const float* src = norm.ptr<float>(0);
    std::memcpy(chw.data() + 0 * plane, src, plane * sizeof(float));
    std::memcpy(chw.data() + 1 * plane, src, plane * sizeof(float));
    std::memcpy(chw.data() + 2 * plane, src, plane * sizeof(float));

    cv::Mat blob(1, static_cast<int>(chw.size()), CV_32F, chw.data());
    return blob.clone(); // own data
}

}  // namespace

bool preprocess_lite_mono_onnx_input(const cv::Mat& ir_raw,
                                     const cv::Size& input_size,
                                     cv::Mat& ir_norm_out) {
    ir_norm_out.release();
    if (ir_raw.empty()) {
        std::cerr << "[lite_mono_onnx] preprocess input is empty\n";
        return false;
    }
    if (input_size.width <= 0 || input_size.height <= 0) {
        std::cerr << "[lite_mono_onnx] invalid preprocess input size: "
                  << input_size.width << "x" << input_size.height << "\n";
        return false;
    }
    ir_norm_out = preprocess_ir_norm(ir_raw, input_size);
    if (ir_norm_out.empty()) {
        std::cerr << "[lite_mono_onnx] preprocess failed\n";
        return false;
    }
    return true;
}

bool infer_lite_mono_onnx_preprocessed(const std::string& onnx_path,
                                       const cv::Mat& ir_norm_resized,
                                       const cv::Size& output_size,
                                       cv::Mat& depth_out,
                                       double external_preprocess_ms) {
    using Clock = std::chrono::steady_clock;
    const auto t_total_start = Clock::now();
    auto stage_start = t_total_start;

    double t_model_load_ms = 0.0;
    double t_init_query_ms = 0.0;
    double t_preprocess_ms = 0.0;
    double t_inputs_set_ms = 0.0;
    double t_run_get_ms = 0.0;
    double t_postprocess_ms = 0.0;
    double t_release_destroy_ms = 0.0;

    depth_out.release();
    if (ir_norm_resized.empty()) {
        std::cerr << "[lite_mono_onnx] empty preprocessed input\n";
        return false;
    }

    try {
        static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "lite_mono");
        static thread_local std::unique_ptr<Ort::Session> session;
        static thread_local std::string session_model_path;
        if (!session || session_model_path != onnx_path) {
            Ort::SessionOptions opts;
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            configure_onnx_cpu(opts);
            session = std::make_unique<Ort::Session>(env, onnx_path.c_str(), opts);
            session_model_path = onnx_path;
            std::cout << "[lite_mono_onnx] session loaded: " << session_model_path << std::endl;
        }
        t_model_load_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
        stage_start = Clock::now();

        Ort::AllocatorWithDefaultOptions allocator;
        auto in_name_alloc = session->GetInputNameAllocated(0, allocator);
        auto out_name_alloc = session->GetOutputNameAllocated(0, allocator);
        const char* input_name = in_name_alloc.get();
        const char* output_name = out_name_alloc.get();
        t_init_query_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
        stage_start = Clock::now();

        cv::Mat input_blob = make_chw_blob_from_norm(ir_norm_resized);
        if (input_blob.empty()) {
            std::cerr << "[lite_mono_onnx] build input blob failed\n";
            return false;
        }
        t_preprocess_ms = external_preprocess_ms +
                          std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
        stage_start = Clock::now();

        const cv::Size input_size(ir_norm_resized.cols, ir_norm_resized.rows);
        std::vector<int64_t> input_shape{1, 3, input_size.height, input_size.width};
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto input_tensor = Ort::Value::CreateTensor<float>(mem_info,
                                                            reinterpret_cast<float*>(input_blob.data),
                                                            input_blob.total(),
                                                            input_shape.data(), input_shape.size());
        t_inputs_set_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
        stage_start = Clock::now();

        std::array<const char*,1> in_names{input_name};
        std::array<const char*,1> out_names{output_name};
        auto outputs = session->Run(Ort::RunOptions{nullptr},
                                    in_names.data(), &input_tensor, 1,
                                    out_names.data(), out_names.size());

        auto& out = outputs.front();
        auto info = out.GetTensorTypeAndShapeInfo();
        auto dims = info.GetShape(); // expect [1,1,H,W]
        if (dims.size() != 4 || dims[1] != 1) {
            std::cerr << "[lite_mono_onnx] unexpected output shape\n";
            return false;
        }
        int h = static_cast<int>(dims[2]);
        int w = static_cast<int>(dims[3]);
        const float* disp = out.GetTensorData<float>();
        t_run_get_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
        stage_start = Clock::now();

        cv::Mat disp_mat(h, w, CV_32F, const_cast<float*>(disp));
        cv::Mat depth = 1.0 / cv::max(disp_mat, 1e-6f);
        const cv::Size final_size = (output_size.width > 0 && output_size.height > 0)
                                        ? output_size
                                        : input_size;
        cv::resize(depth, depth_out, final_size, 0, 0, cv::INTER_LINEAR);
        depth_out = depth_out.clone();
        t_postprocess_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
        stage_start = Clock::now();

        t_release_destroy_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
        const double t_total_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t_total_start).count();

        std::ostringstream timing_oss;
        timing_oss << std::fixed << std::setprecision(2)
                   << "[lite-mono][detail] model_load=" << t_model_load_ms << " ms"
                   << " init_query=" << t_init_query_ms << " ms"
                   << " preprocess=" << t_preprocess_ms << " ms"
                   << " inputs_set=" << t_inputs_set_ms << " ms"
                   << " run_get=" << t_run_get_ms << " ms"
                   << " postprocess=" << t_postprocess_ms << " ms"
                   << " release_destroy=" << t_release_destroy_ms << " ms"
                   << " total=" << t_total_ms << " ms";
        std::cout << timing_oss.str() << std::endl;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[lite_mono_onnx] exception: " << e.what() << std::endl;
        return false;
    }
}

bool infer_lite_mono_onnx(const std::string& onnx_path,
                          const cv::Mat& ir_raw,
                          const cv::Size& input_size,
                          cv::Mat& depth_out) {
    using Clock = std::chrono::steady_clock;
    depth_out.release();
    if (ir_raw.empty()) {
        std::cerr << "[lite_mono_onnx] empty IR input\n";
        return false;
    }
    cv::Mat ir_norm;
    const auto t_pre_start = Clock::now();
    if (!preprocess_lite_mono_onnx_input(ir_raw, input_size, ir_norm)) {
        return false;
    }
    const auto t_pre_end = Clock::now();
    const double t_pre_ms =
        std::chrono::duration<double, std::milli>(t_pre_end - t_pre_start).count();

    if (!infer_lite_mono_onnx_preprocessed(onnx_path, ir_norm, ir_raw.size(), depth_out, t_pre_ms)) {
        return false;
    }
    return true;
}
