#include "infer_lite_mono_rknn.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "rknn_api.h"

#ifndef RKNN_FLAG_COLLECT_PERF_MASK
#define RKNN_FLAG_COLLECT_PERF_MASK 0
#endif
// LITE_MONO_STABLE_MODE=1 \
// LITE_MONO_RKNN_CORE_MASK=0 \
// LITE_MONO_RKNN_RUN_RETRY=5 \
// RTMPOSE_RKNN_CORE_MASK=1 \
// RTMPOSE_RKNN_RUN_RETRY=5 \
// DMS_RKNN_DISABLE_FACE_WORKER=1 \
// DMS_RKNN_WAIT_TIMEOUT_MS=5000 \
// DMS_LOG_LEVEL=3 \
// ./build_rknn/pipeline/person_pipeline_app ...

namespace {

const char* rknn_err_str(int ret);

int read_env_int_local(const char* key, int default_v) {
    const char* v = std::getenv(key);
    if (!v || !*v) return default_v;
    try {
        return std::stoi(v);
    } catch (...) {
        return default_v;
    }
}

rknn_core_mask lite_mono_core_mask_from_env() {
    const char* v = std::getenv("LITE_MONO_RKNN_CORE_MASK");
    if (!v || !*v) return RKNN_NPU_CORE_0;
    const std::string s(v);
    if (s == "auto") return RKNN_NPU_CORE_AUTO;
    if (s == "0") return RKNN_NPU_CORE_0;
    if (s == "1") return RKNN_NPU_CORE_1;
    if (s == "2") return RKNN_NPU_CORE_2;
    if (s == "0_1") return RKNN_NPU_CORE_0_1;
    if (s == "0_1_2" || s == "all") return RKNN_NPU_CORE_0_1_2;
    return RKNN_NPU_CORE_0;
}

int rknn_run_with_retry(rknn_context ctx, const char* tag,
                        int attempts, int sleep_ms) {
    attempts = std::max(1, attempts);
    sleep_ms = std::max(0, sleep_ms);
    int ret = RKNN_ERR_FAIL;
    for (int attempt = 0; attempt < attempts; ++attempt) {
        ret = rknn_run(ctx, nullptr);
        if (ret == RKNN_SUCC) return ret;
        if (attempt + 1 < attempts) {
            std::cerr << "[" << tag << "] rknn_run failed attempt "
                      << (attempt + 1) << "/" << attempts
                      << ", ret=" << ret << " (" << rknn_err_str(ret)
                      << "), retry after " << sleep_ms << " ms\n";
            if (sleep_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
            }
        }
    }
    return ret;
}

const char* rknn_err_str(int ret) {
    switch (ret) {
        case RKNN_SUCC:
            return "RKNN_SUCC";
        case RKNN_ERR_FAIL:
            return "RKNN_ERR_FAIL";
        case RKNN_ERR_TIMEOUT:
            return "RKNN_ERR_TIMEOUT";
        case RKNN_ERR_DEVICE_UNAVAILABLE:
            return "RKNN_ERR_DEVICE_UNAVAILABLE";
        case RKNN_ERR_MALLOC_FAIL:
            return "RKNN_ERR_MALLOC_FAIL";
        case RKNN_ERR_PARAM_INVALID:
            return "RKNN_ERR_PARAM_INVALID";
        case RKNN_ERR_MODEL_INVALID:
            return "RKNN_ERR_MODEL_INVALID";
        case RKNN_ERR_CTX_INVALID:
            return "RKNN_ERR_CTX_INVALID";
        case RKNN_ERR_INPUT_INVALID:
            return "RKNN_ERR_INPUT_INVALID";
        case RKNN_ERR_OUTPUT_INVALID:
            return "RKNN_ERR_OUTPUT_INVALID";
        default:
            return "RKNN_ERR_UNKNOWN";
    }
}

bool load_model(const std::string& path, std::vector<uint8_t>& data) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        std::cerr << "[lite_mono_rknn] cannot open model: " << path << std::endl;
        return false;
    }
    std::streamsize sz = f.tellg();
    f.seekg(0, std::ios::beg);
    data.resize(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(data.data()), sz)) {
        std::cerr << "[lite_mono_rknn] read model failed\n";
        return false;
    }
    return true;
}

bool ends_with(const std::string& value, const std::string& suffix) {
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string tensor_attr_name(const rknn_tensor_attr& attr) {
    return attr.name[0] != '\0' ? std::string(attr.name) : std::string();
}

std::string normalize_tensor_name(std::string name) {
    const size_t slash = name.find_last_of("/\\");
    if (slash != std::string::npos) {
        name = name.substr(slash + 1);
    }
    const size_t colon = name.find(':');
    if (colon != std::string::npos) {
        name = name.substr(0, colon);
    }
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return name;
}

struct LiteMonoSplitPaths {
    bool enabled{false};
    std::string encoder_path;
    std::string depth_path;
};

LiteMonoSplitPaths resolve_split_paths(const std::string& encoder_or_full_path,
                                       const std::string& depth_path_override) {
    namespace fs = std::filesystem;

    LiteMonoSplitPaths paths;
    if (encoder_or_full_path.empty()) {
        return paths;
    }

    if (!depth_path_override.empty()) {
        paths.enabled = true;
        paths.encoder_path = encoder_or_full_path;
        paths.depth_path = depth_path_override;
        return paths;
    }

    if (const char* env_depth = std::getenv("LITE_MONO_SPLIT_DEPTH_RKNN");
        env_depth && *env_depth) {
        paths.enabled = true;
        paths.encoder_path = encoder_or_full_path;
        paths.depth_path = env_depth;
        return paths;
    }

    if (!ends_with(encoder_or_full_path, "_encoder.rknn")) {
        return paths;
    }

    fs::path encoder_path(encoder_or_full_path);
    std::string stem = encoder_path.stem().string();
    constexpr const char* kEncoderSuffix = "_encoder";
    if (!ends_with(stem, kEncoderSuffix)) {
        return paths;
    }
    stem.resize(stem.size() - std::strlen(kEncoderSuffix));
    fs::path depth_path = encoder_path.parent_path() / (stem + "_depth.rknn");
    if (!fs::exists(depth_path)) {
        return paths;
    }

    paths.enabled = true;
    paths.encoder_path = encoder_or_full_path;
    paths.depth_path = depth_path.string();
    return paths;
}

struct LiteMonoRknnCache {
    rknn_context ctx = 0;
    rknn_input_output_num io_num{};
    rknn_tensor_attr input_attr{};
    std::string model_path;
    bool stable_mode = false;

    ~LiteMonoRknnCache() { reset(); }

    void reset() {
        if (ctx != 0) {
            rknn_destroy(ctx);
            ctx = 0;
        }
        io_num = rknn_input_output_num{};
        std::memset(&input_attr, 0, sizeof(input_attr));
        model_path.clear();
        stable_mode = false;
    }

    bool ensure(const std::string& path, bool need_stable_mode) {
        if (ctx != 0 && model_path == path && stable_mode == need_stable_mode) {
            return true;
        }
        reset();

        std::vector<uint8_t> model_data;
        if (!load_model(path, model_data)) return false;

        const uint32_t init_flag = need_stable_mode ? RKNN_FLAG_COLLECT_PERF_MASK : 0;
        int ret = rknn_init(&ctx, model_data.data(), model_data.size(), init_flag, nullptr);
        if (ret != RKNN_SUCC) {
            std::cerr << "[lite_mono_rknn] rknn_init failed, ret=" << ret
                      << " (" << rknn_err_str(ret) << ")\n";
            reset();
            return false;
        }

        ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
        if (ret != RKNN_SUCC || io_num.n_input == 0 || io_num.n_output == 0) {
            std::cerr << "[lite_mono_rknn] query in/out num failed, ret=" << ret
                      << " (" << rknn_err_str(ret) << ")\n";
            reset();
            return false;
        }

        std::memset(&input_attr, 0, sizeof(input_attr));
        input_attr.index = 0;
        ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &input_attr, sizeof(input_attr));
        if (ret != RKNN_SUCC) {
            std::cerr << "[lite_mono_rknn] query input attr failed, ret=" << ret
                      << " (" << rknn_err_str(ret) << ")\n";
            reset();
            return false;
        }

        model_path = path;
        stable_mode = need_stable_mode;
        std::cout << "[lite_mono_rknn] context loaded: " << model_path
                  << " stable_mode=" << (stable_mode ? "on" : "off") << std::endl;
        return true;
    }
};

struct RknnGraphCache {
    rknn_context ctx = 0;
    rknn_input_output_num io_num{};
    std::vector<rknn_tensor_attr> input_attrs;
    std::vector<rknn_tensor_attr> output_attrs;
    std::string model_path;
    bool stable_mode = false;

    ~RknnGraphCache() { reset(); }

    void reset() {
        if (ctx != 0) {
            rknn_destroy(ctx);
            ctx = 0;
        }
        io_num = rknn_input_output_num{};
        input_attrs.clear();
        output_attrs.clear();
        model_path.clear();
        stable_mode = false;
    }

    bool ensure(const std::string& path, bool need_stable_mode, const char* log_tag) {
        if (ctx != 0 && model_path == path && stable_mode == need_stable_mode) {
            return true;
        }
        reset();

        std::vector<uint8_t> model_data;
        if (!load_model(path, model_data)) return false;

        const uint32_t init_flag = need_stable_mode ? RKNN_FLAG_COLLECT_PERF_MASK : 0;
        int ret = rknn_init(&ctx, model_data.data(), model_data.size(), init_flag, nullptr);
        if (ret != RKNN_SUCC) {
            std::cerr << "[" << log_tag << "] rknn_init failed, ret=" << ret
                      << " (" << rknn_err_str(ret) << ")\n";
            reset();
            return false;
        }

        ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
        if (ret != RKNN_SUCC || io_num.n_input == 0 || io_num.n_output == 0) {
            std::cerr << "[" << log_tag << "] query in/out num failed, ret=" << ret
                      << " (" << rknn_err_str(ret) << ")\n";
            reset();
            return false;
        }

        input_attrs.resize(io_num.n_input);
        for (uint32_t i = 0; i < io_num.n_input; ++i) {
            std::memset(&input_attrs[i], 0, sizeof(rknn_tensor_attr));
            input_attrs[i].index = i;
            ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &input_attrs[i], sizeof(rknn_tensor_attr));
            if (ret != RKNN_SUCC) {
                std::cerr << "[" << log_tag << "] query input attr failed, idx=" << i
                          << ", ret=" << ret << " (" << rknn_err_str(ret) << ")\n";
                reset();
                return false;
            }
        }

        output_attrs.resize(io_num.n_output);
        for (uint32_t i = 0; i < io_num.n_output; ++i) {
            std::memset(&output_attrs[i], 0, sizeof(rknn_tensor_attr));
            output_attrs[i].index = i;
            ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &output_attrs[i], sizeof(rknn_tensor_attr));
            if (ret != RKNN_SUCC) {
                std::cerr << "[" << log_tag << "] query output attr failed, idx=" << i
                          << ", ret=" << ret << " (" << rknn_err_str(ret) << ")\n";
                reset();
                return false;
            }
        }

        model_path = path;
        stable_mode = need_stable_mode;
        std::cout << "[" << log_tag << "] context loaded: " << model_path
                  << " inputs=" << io_num.n_input
                  << " outputs=" << io_num.n_output
                  << " stable_mode=" << (stable_mode ? "on" : "off") << std::endl;
        return true;
    }
};

struct LiteMonoSplitRknnCache {
    RknnGraphCache encoder;
    RknnGraphCache depth;

    void reset() {
        encoder.reset();
        depth.reset();
    }

    bool ensure(const std::string& encoder_path,
                const std::string& depth_path,
                bool stable_mode) {
        return encoder.ensure(encoder_path, stable_mode, "lite_mono_encoder_rknn") &&
               depth.ensure(depth_path, stable_mode, "lite_mono_depth_rknn");
    }
};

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
        return cv::Mat::zeros(in_size, CV_32F);
    }

    const double scale_u8 = 255.0 / static_cast<double>(hi - lo);
    const double shift_u8 = -static_cast<double>(lo) * scale_u8;

    cv::Mat gray_u8;
    gray_resized.convertTo(gray_u8, CV_8U, scale_u8, shift_u8);

    cv::Mat resized_f32;
    gray_u8.convertTo(resized_f32, CV_32F, 1.0 / 255.0);
    return resized_f32;
}

struct TensorShape {
    int n = 1;
    int c = 1;
    int h = 0;
    int w = 0;
};

TensorShape parse_tensor_shape(const rknn_tensor_attr& attr) {
    TensorShape s;
    if (attr.n_dims >= 4) {
        if (attr.fmt == RKNN_TENSOR_NHWC) {
            s.n = static_cast<int>(attr.dims[0]);
            s.h = static_cast<int>(attr.dims[1]);
            s.w = static_cast<int>(attr.dims[2]);
            s.c = static_cast<int>(attr.dims[3]);
        } else {
            s.n = static_cast<int>(attr.dims[0]);
            s.c = static_cast<int>(attr.dims[1]);
            s.h = static_cast<int>(attr.dims[2]);
            s.w = static_cast<int>(attr.dims[3]);
        }
    } else if (attr.n_dims == 3) {
        if (attr.fmt == RKNN_TENSOR_NHWC) {
            s.h = static_cast<int>(attr.dims[0]);
            s.w = static_cast<int>(attr.dims[1]);
            s.c = static_cast<int>(attr.dims[2]);
        } else {
            s.c = static_cast<int>(attr.dims[0]);
            s.h = static_cast<int>(attr.dims[1]);
            s.w = static_cast<int>(attr.dims[2]);
        }
    } else if (attr.n_dims == 2) {
        s.h = static_cast<int>(attr.dims[0]);
        s.w = static_cast<int>(attr.dims[1]);
        s.c = 1;
    } else if (attr.n_dims == 1) {
        s.h = 1;
        s.w = static_cast<int>(attr.dims[0]);
        s.c = 1;
    }
    return s;
}

TensorShape parse_output_shape(const rknn_tensor_attr& attr, size_t total_elem,
                               int fallback_h, int fallback_w) {
    TensorShape s = parse_tensor_shape(attr);
    if (s.h <= 0 || s.w <= 0 || s.c <= 0 || static_cast<size_t>(s.h) * s.w * s.c > total_elem) {
        if (fallback_h > 0 && fallback_w > 0 &&
            static_cast<size_t>(fallback_h) * fallback_w <= total_elem) {
            s.h = fallback_h;
            s.w = fallback_w;
            s.c = static_cast<int>(total_elem / (static_cast<size_t>(fallback_h) * fallback_w));
            s.c = std::max(1, s.c);
        } else {
            const int sq = static_cast<int>(std::round(std::sqrt(static_cast<double>(total_elem))));
            if (static_cast<size_t>(sq) * sq == total_elem) {
                s.h = sq;
                s.w = sq;
            } else {
                s.h = 1;
                s.w = static_cast<int>(total_elem);
            }
            s.c = 1;
        }
    }
    return s;
}

size_t tensor_numel(const TensorShape& s) {
    const size_t n = static_cast<size_t>(std::max(1, s.n));
    const size_t c = static_cast<size_t>(std::max(1, s.c));
    const size_t h = static_cast<size_t>(std::max(1, s.h));
    const size_t w = static_cast<size_t>(std::max(1, s.w));
    return n * c * h * w;
}

inline int clamp_int(int v, int lo, int hi) {
    return std::max(lo, std::min(v, hi));
}

void pack_input_nchw_float(const cv::Mat& ir_norm, std::vector<float>& out) {
    const int h = ir_norm.rows;
    const int w = ir_norm.cols;
    const int hw = h * w;
    out.resize(3 * hw);
    for (int y = 0; y < h; ++y) {
        const float* row = ir_norm.ptr<float>(y);
        for (int x = 0; x < w; ++x) {
            const float v = row[x];
            out[0 * hw + y * w + x] = v;
            out[1 * hw + y * w + x] = v;
            out[2 * hw + y * w + x] = v;
        }
    }
}

void pack_input_nhwc_float(const cv::Mat& ir_norm, std::vector<float>& out) {
    const int h = ir_norm.rows;
    const int w = ir_norm.cols;
    out.resize(3 * h * w);
    for (int y = 0; y < h; ++y) {
        const float* row = ir_norm.ptr<float>(y);
        for (int x = 0; x < w; ++x) {
            const float v = row[x];
            const size_t base = static_cast<size_t>(y * w + x) * 3;
            out[base + 0] = v;
            out[base + 1] = v;
            out[base + 2] = v;
        }
    }
}

void pack_input_nchw_int8(const cv::Mat& ir_norm, std::vector<int8_t>& out,
                          float scale, int32_t zp) {
    const int h = ir_norm.rows;
    const int w = ir_norm.cols;
    const int hw = h * w;
    out.resize(3 * hw);
    for (int y = 0; y < h; ++y) {
        const float* row = ir_norm.ptr<float>(y);
        for (int x = 0; x < w; ++x) {
            const float v = row[x];
            const int q = (scale > 1e-12f)
                              ? static_cast<int>(std::round(v / scale + static_cast<float>(zp)))
                              : static_cast<int>(std::round(v * 255.f)) - 128;
            const int8_t q8 = static_cast<int8_t>(clamp_int(q, -128, 127));
            out[0 * hw + y * w + x] = q8;
            out[1 * hw + y * w + x] = q8;
            out[2 * hw + y * w + x] = q8;
        }
    }
}

void pack_input_nhwc_int8(const cv::Mat& ir_norm, std::vector<int8_t>& out,
                          float scale, int32_t zp) {
    const int h = ir_norm.rows;
    const int w = ir_norm.cols;
    out.resize(3 * h * w);
    for (int y = 0; y < h; ++y) {
        const float* row = ir_norm.ptr<float>(y);
        for (int x = 0; x < w; ++x) {
            const float v = row[x];
            const int q = (scale > 1e-12f)
                              ? static_cast<int>(std::round(v / scale + static_cast<float>(zp)))
                              : static_cast<int>(std::round(v * 255.f)) - 128;
            const int8_t q8 = static_cast<int8_t>(clamp_int(q, -128, 127));
            const size_t base = static_cast<size_t>(y * w + x) * 3;
            out[base + 0] = q8;
            out[base + 1] = q8;
            out[base + 2] = q8;
        }
    }
}

void pack_input_nchw_uint8(const cv::Mat& ir_norm, std::vector<uint8_t>& out,
                           float scale, int32_t zp) {
    const int h = ir_norm.rows;
    const int w = ir_norm.cols;
    const int hw = h * w;
    out.resize(3 * hw);
    for (int y = 0; y < h; ++y) {
        const float* row = ir_norm.ptr<float>(y);
        for (int x = 0; x < w; ++x) {
            const float v = row[x];
            const int q = (scale > 1e-12f)
                              ? static_cast<int>(std::round(v / scale + static_cast<float>(zp)))
                              : static_cast<int>(std::round(v * 255.f));
            const uint8_t q8 = static_cast<uint8_t>(clamp_int(q, 0, 255));
            out[0 * hw + y * w + x] = q8;
            out[1 * hw + y * w + x] = q8;
            out[2 * hw + y * w + x] = q8;
        }
    }
}

void pack_input_nhwc_uint8(const cv::Mat& ir_norm, std::vector<uint8_t>& out,
                           float scale, int32_t zp) {
    const int h = ir_norm.rows;
    const int w = ir_norm.cols;
    out.resize(3 * h * w);
    for (int y = 0; y < h; ++y) {
        const float* row = ir_norm.ptr<float>(y);
        for (int x = 0; x < w; ++x) {
            const float v = row[x];
            const int q = (scale > 1e-12f)
                              ? static_cast<int>(std::round(v / scale + static_cast<float>(zp)))
                              : static_cast<int>(std::round(v * 255.f));
            const uint8_t q8 = static_cast<uint8_t>(clamp_int(q, 0, 255));
            const size_t base = static_cast<size_t>(y * w + x) * 3;
            out[base + 0] = q8;
            out[base + 1] = q8;
            out[base + 2] = q8;
        }
    }
}

cv::Mat extract_disp_map(const float* out_data, size_t total_elem, const rknn_tensor_attr& out_attr,
                         int fallback_h, int fallback_w) {
    TensorShape s = parse_output_shape(out_attr, total_elem, fallback_h, fallback_w);
    const size_t hw = static_cast<size_t>(s.h) * s.w;
    if (hw == 0 || hw > total_elem) {
        throw std::runtime_error("Invalid output tensor shape.");
    }

    cv::Mat disp(s.h, s.w, CV_32F);
    if (out_attr.n_dims >= 4 && out_attr.fmt == RKNN_TENSOR_NHWC && s.c > 1) {
        for (int y = 0; y < s.h; ++y) {
            float* dst = disp.ptr<float>(y);
            for (int x = 0; x < s.w; ++x) {
                const size_t src_idx = (static_cast<size_t>(y) * s.w + x) * s.c;
                dst[x] = out_data[src_idx];
            }
        }
    } else {
        std::memcpy(disp.ptr<float>(0), out_data, hw * sizeof(float));
    }

    return disp;
}

struct FloatTensor {
    std::string name;
    TensorShape shape;
    rknn_tensor_format fmt{RKNN_TENSOR_NCHW};
    std::vector<float> data;
};

FloatTensor clone_output_tensor(const rknn_output& out, const rknn_tensor_attr& attr) {
    FloatTensor tensor;
    tensor.name = normalize_tensor_name(tensor_attr_name(attr));
    const size_t elem = out.size / sizeof(float);
    tensor.shape = parse_output_shape(attr, elem, 0, 0);
    tensor.fmt = attr.fmt;
    tensor.data.resize(elem);
    std::memcpy(tensor.data.data(), out.buf, out.size);
    return tensor;
}

void quantize_tensor_uint8(const std::vector<float>& src, std::vector<uint8_t>& dst,
                           float scale, int32_t zp) {
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        const int q = (scale > 1e-12f)
                          ? static_cast<int>(std::round(src[i] / scale + static_cast<float>(zp)))
                          : static_cast<int>(std::round(src[i] * 255.f));
        dst[i] = static_cast<uint8_t>(clamp_int(q, 0, 255));
    }
}

void quantize_tensor_int8(const std::vector<float>& src, std::vector<int8_t>& dst,
                          float scale, int32_t zp) {
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        const int q = (scale > 1e-12f)
                          ? static_cast<int>(std::round(src[i] / scale + static_cast<float>(zp)))
                          : static_cast<int>(std::round(src[i] * 255.f)) - 128;
        dst[i] = static_cast<int8_t>(clamp_int(q, -128, 127));
    }
}

bool reorder_tensor_if_needed(const FloatTensor& src,
                              rknn_tensor_format dst_fmt,
                              std::vector<float>& dst) {
    if (src.data.empty()) {
        dst.clear();
        return false;
    }

    const bool src_known = src.fmt == RKNN_TENSOR_NCHW || src.fmt == RKNN_TENSOR_NHWC;
    const bool dst_known = dst_fmt == RKNN_TENSOR_NCHW || dst_fmt == RKNN_TENSOR_NHWC;
    if (!src_known || !dst_known || src.fmt == dst_fmt) {
        dst = src.data;
        return true;
    }

    if (src.shape.h <= 0 || src.shape.w <= 0 || src.shape.c <= 0) {
        dst = src.data;
        return true;
    }

    const size_t total = tensor_numel(src.shape);
    if (total != src.data.size()) {
        dst = src.data;
        return true;
    }

    dst.resize(total);
    const int n = std::max(1, src.shape.n);
    const int c = std::max(1, src.shape.c);
    const int h = std::max(1, src.shape.h);
    const int w = std::max(1, src.shape.w);
    for (int ni = 0; ni < n; ++ni) {
        for (int ci = 0; ci < c; ++ci) {
            for (int yi = 0; yi < h; ++yi) {
                for (int xi = 0; xi < w; ++xi) {
                    const size_t nchw_idx =
                        ((static_cast<size_t>(ni) * c + ci) * h + yi) * w + xi;
                    const size_t nhwc_idx =
                        ((static_cast<size_t>(ni) * h + yi) * w + xi) * c + ci;
                    if (src.fmt == RKNN_TENSOR_NCHW && dst_fmt == RKNN_TENSOR_NHWC) {
                        dst[nhwc_idx] = src.data[nchw_idx];
                    } else if (src.fmt == RKNN_TENSOR_NHWC && dst_fmt == RKNN_TENSOR_NCHW) {
                        dst[nchw_idx] = src.data[nhwc_idx];
                    }
                }
            }
        }
    }
    return true;
}

int match_tensor_index(const std::vector<FloatTensor>& tensors,
                       const rknn_tensor_attr& input_attr,
                       size_t fallback_index) {
    const std::string input_name = normalize_tensor_name(tensor_attr_name(input_attr));
    if (!input_name.empty()) {
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (!tensors[i].name.empty() && tensors[i].name == input_name) {
                return static_cast<int>(i);
            }
        }
    }
    if (fallback_index < tensors.size()) {
        return static_cast<int>(fallback_index);
    }
    return -1;
}

bool infer_lite_mono_rknn_split_preprocessed_impl(const std::string& encoder_rknn_path,
                                                  const std::string& depth_rknn_path,
                                                  const cv::Mat& ir_norm_resized,
                                                  const cv::Size& output_size,
                                                  bool int8_input,
                                                  cv::Mat& depth_out,
                                                  bool stable_mode,
                                                  double external_preprocess_ms) {
    using Clock = std::chrono::steady_clock;
    const auto t_total_start = Clock::now();
    auto stage_start = t_total_start;

    double t_model_load_ms = 0.0;
    double t_preprocess_ms = 0.0;
    double t_encoder_inputs_set_ms = 0.0;
    double t_encoder_run_get_ms = 0.0;
    double t_depth_inputs_set_ms = 0.0;
    double t_depth_run_get_ms = 0.0;
    double t_postprocess_ms = 0.0;
    double t_release_destroy_ms = 0.0;

    depth_out.release();
    if (ir_norm_resized.empty()) {
        std::cerr << "[lite_mono_rknn] empty preprocessed input\n";
        return false;
    }

    static thread_local LiteMonoSplitRknnCache cache;
    if (!cache.ensure(encoder_rknn_path, depth_rknn_path, stable_mode)) return false;
    t_model_load_ms = std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    stage_start = Clock::now();

    rknn_context encoder_ctx = cache.encoder.ctx;
    rknn_context depth_ctx = cache.depth.ctx;
    const auto& encoder_input_attr = cache.encoder.input_attrs.front();
    const auto& encoder_output_attrs = cache.encoder.output_attrs;
    const auto& depth_input_attrs = cache.depth.input_attrs;
    const auto& depth_output_attrs = cache.depth.output_attrs;

    (void)rknn_set_core_mask(encoder_ctx, lite_mono_core_mask_from_env());
    (void)rknn_set_core_mask(depth_ctx, lite_mono_core_mask_from_env());

    TensorShape encoder_in = parse_tensor_shape(encoder_input_attr);
    const int input_h = (encoder_in.h > 0) ? encoder_in.h : ir_norm_resized.rows;
    const int input_w = (encoder_in.w > 0) ? encoder_in.w : ir_norm_resized.cols;
    if (input_h <= 0 || input_w <= 0) {
        std::cerr << "[lite_mono_rknn] invalid split encoder input size: "
                  << input_h << "x" << input_w << "\n";
        cache.reset();
        return false;
    }
    if (int8_input && encoder_input_attr.type == RKNN_TENSOR_FLOAT32) {
        std::cerr << "[lite_mono_rknn] warning: int8_input=true but split encoder input type is FLOAT32, use FLOAT32\n";
    }

    cv::Mat ir_norm;
    if (ir_norm_resized.channels() != 1) {
        cv::cvtColor(ir_norm_resized, ir_norm, cv::COLOR_BGR2GRAY);
    } else if (ir_norm_resized.type() == CV_32FC1) {
        ir_norm = ir_norm_resized;
    } else if (ir_norm_resized.type() == CV_8UC1) {
        ir_norm_resized.convertTo(ir_norm, CV_32F, 1.0 / 255.0);
    } else if (ir_norm_resized.type() == CV_16UC1) {
        ir_norm_resized.convertTo(ir_norm, CV_32F, 1.0 / 65535.0);
    } else {
        ir_norm_resized.convertTo(ir_norm, CV_32F);
    }
    if (ir_norm.size() != cv::Size(input_w, input_h)) {
        cv::resize(ir_norm, ir_norm, cv::Size(input_w, input_h), 0, 0, cv::INTER_LINEAR);
    }
    cv::min(ir_norm, 1.0f, ir_norm);
    cv::max(ir_norm, 0.0f, ir_norm);
    t_preprocess_ms = external_preprocess_ms +
                      std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    stage_start = Clock::now();

    std::vector<float> encoder_input_f32;
    std::vector<int8_t> encoder_input_i8;
    std::vector<uint8_t> encoder_input_u8;
    const bool encoder_use_nhwc = (encoder_input_attr.fmt == RKNN_TENSOR_NHWC);

    rknn_input encoder_input{};
    encoder_input.index = 0;
    encoder_input.pass_through = 0;
    encoder_input.fmt = encoder_use_nhwc ? RKNN_TENSOR_NHWC : RKNN_TENSOR_NCHW;

    if (encoder_input_attr.type == RKNN_TENSOR_UINT8) {
        if (encoder_use_nhwc) {
            pack_input_nhwc_uint8(ir_norm, encoder_input_u8, encoder_input_attr.scale, encoder_input_attr.zp);
        } else {
            pack_input_nchw_uint8(ir_norm, encoder_input_u8, encoder_input_attr.scale, encoder_input_attr.zp);
        }
        encoder_input.type = RKNN_TENSOR_UINT8;
        encoder_input.size = static_cast<uint32_t>(encoder_input_u8.size());
        encoder_input.buf = encoder_input_u8.data();
    } else if (encoder_input_attr.type == RKNN_TENSOR_INT8) {
        if (encoder_use_nhwc) {
            pack_input_nhwc_int8(ir_norm, encoder_input_i8, encoder_input_attr.scale, encoder_input_attr.zp);
        } else {
            pack_input_nchw_int8(ir_norm, encoder_input_i8, encoder_input_attr.scale, encoder_input_attr.zp);
        }
        encoder_input.type = RKNN_TENSOR_INT8;
        encoder_input.size = static_cast<uint32_t>(encoder_input_i8.size());
        encoder_input.buf = encoder_input_i8.data();
    } else {
        if (encoder_use_nhwc) {
            pack_input_nhwc_float(ir_norm, encoder_input_f32);
        } else {
            pack_input_nchw_float(ir_norm, encoder_input_f32);
        }
        encoder_input.type = RKNN_TENSOR_FLOAT32;
        encoder_input.size = static_cast<uint32_t>(encoder_input_f32.size() * sizeof(float));
        encoder_input.buf = encoder_input_f32.data();
    }

    int ret = rknn_inputs_set(encoder_ctx, 1, &encoder_input);
    if (ret != RKNN_SUCC) {
        std::cerr << "[lite_mono_rknn] split encoder inputs_set failed, ret=" << ret
                  << " (" << rknn_err_str(ret) << ")\n";
        cache.reset();
        return false;
    }
    t_encoder_inputs_set_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    stage_start = Clock::now();

    ret = rknn_run_with_retry(encoder_ctx, "lite_mono_encoder_rknn",
                              read_env_int_local("LITE_MONO_RKNN_RUN_RETRY", 1),
                              read_env_int_local("LITE_MONO_RKNN_RETRY_SLEEP_MS", 2));
    if (ret != RKNN_SUCC) {
        std::cerr << "[lite_mono_rknn] split encoder rknn_run failed, ret=" << ret
                  << " (" << rknn_err_str(ret) << ")\n";
        cache.reset();
        return false;
    }

    std::vector<rknn_output> encoder_outs(cache.encoder.io_num.n_output);
    for (uint32_t i = 0; i < cache.encoder.io_num.n_output; ++i) {
        encoder_outs[i].index = i;
        encoder_outs[i].want_float = 1;
        encoder_outs[i].is_prealloc = 0;
    }
    ret = rknn_outputs_get(encoder_ctx, cache.encoder.io_num.n_output, encoder_outs.data(), nullptr);
    if (ret != RKNN_SUCC) {
        std::cerr << "[lite_mono_rknn] split encoder outputs_get failed, ret=" << ret
                  << " (" << rknn_err_str(ret) << ")\n";
        cache.reset();
        return false;
    }
    const bool encoder_outputs_acquired = true;
    t_encoder_run_get_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    stage_start = Clock::now();

    std::vector<FloatTensor> encoder_tensors;
    encoder_tensors.reserve(encoder_outs.size());
    for (size_t i = 0; i < encoder_outs.size(); ++i) {
        if (encoder_outs[i].buf == nullptr || encoder_outs[i].size < sizeof(float)) {
            std::cerr << "[lite_mono_rknn] split encoder output[" << i << "] is empty\n";
            rknn_outputs_release(encoder_ctx, cache.encoder.io_num.n_output, encoder_outs.data());
            cache.reset();
            return false;
        }
        encoder_tensors.push_back(clone_output_tensor(encoder_outs[i], encoder_output_attrs[i]));
    }
    if (encoder_outputs_acquired) {
        rknn_outputs_release(encoder_ctx, cache.encoder.io_num.n_output, encoder_outs.data());
    }

    std::vector<rknn_input> depth_inputs(cache.depth.io_num.n_input);
    std::vector<std::vector<float>> depth_input_f32(cache.depth.io_num.n_input);
    std::vector<std::vector<int8_t>> depth_input_i8(cache.depth.io_num.n_input);
    std::vector<std::vector<uint8_t>> depth_input_u8(cache.depth.io_num.n_input);
    for (size_t i = 0; i < depth_inputs.size(); ++i) {
        const rknn_tensor_attr& input_attr = depth_input_attrs[i];
        const int src_index = match_tensor_index(encoder_tensors, input_attr, i);
        if (src_index < 0) {
            std::cerr << "[lite_mono_rknn] split depth input[" << i
                      << "] cannot find matching encoder feature\n";
            cache.reset();
            return false;
        }

        std::vector<float> ordered;
        if (!reorder_tensor_if_needed(encoder_tensors[static_cast<size_t>(src_index)],
                                      input_attr.fmt,
                                      ordered)) {
            std::cerr << "[lite_mono_rknn] split depth input[" << i
                      << "] format conversion failed\n";
            cache.reset();
            return false;
        }

        rknn_input in{};
        in.index = static_cast<uint32_t>(i);
        in.pass_through = 0;
        in.fmt = (input_attr.fmt == RKNN_TENSOR_NHWC) ? RKNN_TENSOR_NHWC : RKNN_TENSOR_NCHW;

        if (input_attr.type == RKNN_TENSOR_UINT8) {
            quantize_tensor_uint8(ordered, depth_input_u8[i], input_attr.scale, input_attr.zp);
            in.type = RKNN_TENSOR_UINT8;
            in.size = static_cast<uint32_t>(depth_input_u8[i].size());
            in.buf = depth_input_u8[i].data();
        } else if (input_attr.type == RKNN_TENSOR_INT8) {
            quantize_tensor_int8(ordered, depth_input_i8[i], input_attr.scale, input_attr.zp);
            in.type = RKNN_TENSOR_INT8;
            in.size = static_cast<uint32_t>(depth_input_i8[i].size());
            in.buf = depth_input_i8[i].data();
        } else {
            depth_input_f32[i] = std::move(ordered);
            in.type = RKNN_TENSOR_FLOAT32;
            in.size = static_cast<uint32_t>(depth_input_f32[i].size() * sizeof(float));
            in.buf = depth_input_f32[i].data();
        }
        depth_inputs[i] = in;
    }

    ret = rknn_inputs_set(depth_ctx, cache.depth.io_num.n_input, depth_inputs.data());
    if (ret != RKNN_SUCC) {
        std::cerr << "[lite_mono_rknn] split depth inputs_set failed, ret=" << ret
                  << " (" << rknn_err_str(ret) << ")\n";
        cache.reset();
        return false;
    }
    t_depth_inputs_set_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    stage_start = Clock::now();

    ret = rknn_run_with_retry(depth_ctx, "lite_mono_depth_rknn",
                              read_env_int_local("LITE_MONO_RKNN_RUN_RETRY", 1),
                              read_env_int_local("LITE_MONO_RKNN_RETRY_SLEEP_MS", 2));
    if (ret != RKNN_SUCC) {
        std::cerr << "[lite_mono_rknn] split depth rknn_run failed, ret=" << ret
                  << " (" << rknn_err_str(ret) << ")\n";
        cache.reset();
        return false;
    }

    std::vector<rknn_output> depth_outs(cache.depth.io_num.n_output);
    for (uint32_t i = 0; i < cache.depth.io_num.n_output; ++i) {
        depth_outs[i].index = i;
        depth_outs[i].want_float = 1;
        depth_outs[i].is_prealloc = 0;
    }
    ret = rknn_outputs_get(depth_ctx, cache.depth.io_num.n_output, depth_outs.data(), nullptr);
    if (ret != RKNN_SUCC) {
        std::cerr << "[lite_mono_rknn] split depth outputs_get failed, ret=" << ret
                  << " (" << rknn_err_str(ret) << ")\n";
        cache.reset();
        return false;
    }
    const bool depth_outputs_acquired = true;
    t_depth_run_get_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    stage_start = Clock::now();

    if (depth_outs[0].buf == nullptr || depth_outs[0].size < sizeof(float)) {
        std::cerr << "[lite_mono_rknn] split depth output tensor is empty\n";
        rknn_outputs_release(depth_ctx, cache.depth.io_num.n_output, depth_outs.data());
        cache.reset();
        return false;
    }

    const float* out_data = static_cast<const float*>(depth_outs[0].buf);
    const size_t out_elem = depth_outs[0].size / sizeof(float);
    cv::Mat disp;
    try {
        disp = extract_disp_map(out_data, out_elem, depth_output_attrs[0], input_h, input_w);
    } catch (const std::exception& e) {
        std::cerr << "[lite_mono_rknn] split depth parse output failed: " << e.what() << "\n";
        rknn_outputs_release(depth_ctx, cache.depth.io_num.n_output, depth_outs.data());
        cache.reset();
        return false;
    }

    cv::Mat disp_safe;
    cv::max(disp, 1e-6f, disp_safe);
    cv::Mat depth = 1.0f / disp_safe;
    const cv::Size final_size = (output_size.width > 0 && output_size.height > 0)
                                    ? output_size
                                    : cv::Size(ir_norm_resized.cols, ir_norm_resized.rows);
    cv::resize(depth, depth_out, final_size, 0, 0, cv::INTER_LINEAR);
    depth_out = depth_out.clone();
    t_postprocess_ms = std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    stage_start = Clock::now();

    if (depth_outputs_acquired) {
        rknn_outputs_release(depth_ctx, cache.depth.io_num.n_output, depth_outs.data());
    }

    t_release_destroy_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    const double t_total_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t_total_start).count();

    std::ostringstream timing_oss;
    timing_oss << std::fixed << std::setprecision(2)
               << "[lite-mono][detail] model_load=" << t_model_load_ms << " ms"
               << " preprocess=" << t_preprocess_ms << " ms"
               << " encoder_inputs_set=" << t_encoder_inputs_set_ms << " ms"
               << " encoder_run_get=" << t_encoder_run_get_ms << " ms"
               << " depth_inputs_set=" << t_depth_inputs_set_ms << " ms"
               << " depth_run_get=" << t_depth_run_get_ms << " ms"
               << " postprocess=" << t_postprocess_ms << " ms"
               << " release_destroy=" << t_release_destroy_ms << " ms"
               << " total=" << t_total_ms << " ms"
               << " split=1";
    std::cout << timing_oss.str() << std::endl;

    return true;
}

bool infer_lite_mono_rknn_split_impl(const std::string& encoder_rknn_path,
                                     const std::string& depth_rknn_path,
                                     const cv::Mat& ir_raw,
                                     const cv::Size& input_size,
                                     bool int8_input,
                                     cv::Mat& depth_out,
                                     bool stable_mode) {
    depth_out.release();
    if (ir_raw.empty()) {
        std::cerr << "[lite_mono_rknn] empty IR input\n";
        return false;
    }
    cv::Mat ir_norm = preprocess_ir_norm(ir_raw, input_size);
    if (ir_norm.empty()) {
        std::cerr << "[lite_mono_rknn] preprocess failed\n";
        return false;
    }
    return infer_lite_mono_rknn_split_preprocessed_impl(encoder_rknn_path,
                                                        depth_rknn_path,
                                                        ir_norm,
                                                        ir_raw.size(),
                                                        int8_input,
                                                        depth_out,
                                                        stable_mode,
                                                        0.0);
}

}  // namespace

bool infer_lite_mono_rknn(const std::string& rknn_path,
                          const cv::Mat& ir_raw,
                          const cv::Size& input_size,
                          bool int8_input,
                          const char* target,
                          cv::Mat& depth_out,
                          bool stable_mode,
                          const std::string& depth_rknn_path) {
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
    if (ir_raw.empty()) {
        std::cerr << "[lite_mono_rknn] empty IR input\n";
        return false;
    }

    const LiteMonoSplitPaths split_paths = resolve_split_paths(rknn_path, depth_rknn_path);
    if (split_paths.enabled) {
        return infer_lite_mono_rknn_split_impl(split_paths.encoder_path,
                                               split_paths.depth_path,
                                               ir_raw,
                                               input_size,
                                               int8_input,
                                               depth_out,
                                               stable_mode);
    }

    static thread_local LiteMonoRknnCache cache;
    if (!cache.ensure(rknn_path, stable_mode)) return false;
    t_model_load_ms = std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    t_init_query_ms = 0.0;
    stage_start = Clock::now();

    rknn_context ctx = cache.ctx;
    const rknn_input_output_num io_num = cache.io_num;
    rknn_tensor_attr input_attr = cache.input_attr;
    bool outputs_acquired = false;
    std::vector<rknn_output> outs;

    int ret = RKNN_SUCC;

    // Default to core 0 so mono/det/pose can be split across 0/1/2.
    (void)rknn_set_core_mask(ctx, lite_mono_core_mask_from_env());

    TensorShape model_in = parse_tensor_shape(input_attr);
    const int input_h = (input_size.height > 0) ? input_size.height : model_in.h;
    const int input_w = (input_size.width > 0) ? input_size.width : model_in.w;
    if (input_h <= 0 || input_w <= 0) {
        std::cerr << "[lite_mono_rknn] invalid input size: " << input_h << "x" << input_w << "\n";
        cache.reset();
        return false;
    }
    if (int8_input && input_attr.type == RKNN_TENSOR_FLOAT32) {
        std::cerr << "[lite_mono_rknn] warning: int8_input=true but model input type is FLOAT32, use FLOAT32\n";
    }

    cv::Mat ir_norm = preprocess_ir_norm(ir_raw, cv::Size(input_w, input_h));
    t_preprocess_ms = std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    stage_start = Clock::now();

    std::vector<float> input_f32;
    std::vector<int8_t> input_i8;
    std::vector<uint8_t> input_u8;
    const bool use_nhwc = (input_attr.fmt == RKNN_TENSOR_NHWC);

    rknn_input in{};
    in.index = 0;
    in.pass_through = 0;
    in.fmt = use_nhwc ? RKNN_TENSOR_NHWC : RKNN_TENSOR_NCHW;

    if (input_attr.type == RKNN_TENSOR_UINT8) {
        if (use_nhwc) {
            pack_input_nhwc_uint8(ir_norm, input_u8, input_attr.scale, input_attr.zp);
        } else {
            pack_input_nchw_uint8(ir_norm, input_u8, input_attr.scale, input_attr.zp);
        }
        in.type = RKNN_TENSOR_UINT8;
        in.size = static_cast<uint32_t>(input_u8.size());
        in.buf = input_u8.data();
    } else if (input_attr.type == RKNN_TENSOR_INT8) {
        if (use_nhwc) {
            pack_input_nhwc_int8(ir_norm, input_i8, input_attr.scale, input_attr.zp);
        } else {
            pack_input_nchw_int8(ir_norm, input_i8, input_attr.scale, input_attr.zp);
        }
        in.type = RKNN_TENSOR_INT8;
        in.size = static_cast<uint32_t>(input_i8.size());
        in.buf = input_i8.data();
    } else {
        if (use_nhwc) {
            pack_input_nhwc_float(ir_norm, input_f32);
        } else {
            pack_input_nchw_float(ir_norm, input_f32);
        }
        in.type = RKNN_TENSOR_FLOAT32;
        in.size = static_cast<uint32_t>(input_f32.size() * sizeof(float));
        in.buf = input_f32.data();
    }

    ret = rknn_inputs_set(ctx, 1, &in);
    if (ret != RKNN_SUCC) {
        std::cerr << "[lite_mono_rknn] inputs_set failed, ret=" << ret
                  << " (" << rknn_err_str(ret) << ")\n";
        cache.reset();
        return false;
    }
    t_inputs_set_ms = std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    stage_start = Clock::now();

    ret = rknn_run_with_retry(ctx, "lite_mono_rknn",
                              read_env_int_local("LITE_MONO_RKNN_RUN_RETRY", 1),
                              read_env_int_local("LITE_MONO_RKNN_RETRY_SLEEP_MS", 2));
    if (ret != RKNN_SUCC) {
        std::cerr << "[lite_mono_rknn] rknn_run failed, ret=" << ret
                  << " (" << rknn_err_str(ret) << ")\n";
        cache.reset();
        return false;
    }

    outs.resize(io_num.n_output);
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        outs[i].index = i;
        outs[i].want_float = 1;
        outs[i].is_prealloc = 0;
    }
    ret = rknn_outputs_get(ctx, io_num.n_output, outs.data(), nullptr);
    if (ret != RKNN_SUCC) {
        std::cerr << "[lite_mono_rknn] outputs_get failed, ret=" << ret
                  << " (" << rknn_err_str(ret) << ")\n";
        cache.reset();
        return false;
    }
    outputs_acquired = true;
    t_run_get_ms = std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    stage_start = Clock::now();

    if (outs[0].buf == nullptr || outs[0].size < sizeof(float)) {
        std::cerr << "[lite_mono_rknn] empty output tensor\n";
        rknn_outputs_release(ctx, io_num.n_output, outs.data());
        cache.reset();
        return false;
    }

    rknn_tensor_attr out_attr{};
    out_attr.index = 0;
    ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attr, sizeof(out_attr));
    if (ret != RKNN_SUCC) {
        std::memset(&out_attr, 0, sizeof(out_attr));
    }

    const float* out_data = static_cast<const float*>(outs[0].buf);
    const size_t out_elem = outs[0].size / sizeof(float);
    cv::Mat disp;
    try {
        disp = extract_disp_map(out_data, out_elem, out_attr, input_h, input_w);
    } catch (const std::exception& e) {
        std::cerr << "[lite_mono_rknn] parse output failed: " << e.what() << "\n";
        rknn_outputs_release(ctx, io_num.n_output, outs.data());
        cache.reset();
        return false;
    }

    cv::Mat disp_safe;
    cv::max(disp, 1e-6f, disp_safe);
    cv::Mat depth = 1.0f / disp_safe;
    cv::resize(depth, depth_out, ir_raw.size(), 0, 0, cv::INTER_LINEAR);
    depth_out = depth_out.clone();
    t_postprocess_ms = std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    stage_start = Clock::now();

    if (outputs_acquired) {
        rknn_outputs_release(ctx, io_num.n_output, outs.data());
    }

    t_release_destroy_ms = std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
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
}

bool preprocess_lite_mono_rknn_input(const cv::Mat& ir_raw,
                                     const cv::Size& input_size,
                                     cv::Mat& ir_norm_out) {
    ir_norm_out.release();
    if (ir_raw.empty()) {
        std::cerr << "[lite_mono_rknn] preprocess input is empty\n";
        return false;
    }
    if (input_size.width <= 0 || input_size.height <= 0) {
        std::cerr << "[lite_mono_rknn] invalid preprocess input size: "
                  << input_size.width << "x" << input_size.height << "\n";
        return false;
    }
    ir_norm_out = preprocess_ir_norm(ir_raw, input_size);
    if (ir_norm_out.empty()) {
        std::cerr << "[lite_mono_rknn] preprocess failed\n";
        return false;
    }
    return true;
}

bool infer_lite_mono_rknn_preprocessed(const std::string& rknn_path,
                                       const cv::Mat& ir_norm_resized,
                                       const cv::Size& output_size,
                                       bool int8_input,
                                       const char* target,
                                       cv::Mat& depth_out,
                                       bool stable_mode,
                                       double external_preprocess_ms,
                                       const std::string& depth_rknn_path) {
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
        std::cerr << "[lite_mono_rknn] empty preprocessed input\n";
        return false;
    }

    const LiteMonoSplitPaths split_paths = resolve_split_paths(rknn_path, depth_rknn_path);
    if (split_paths.enabled) {
        return infer_lite_mono_rknn_split_preprocessed_impl(split_paths.encoder_path,
                                                            split_paths.depth_path,
                                                            ir_norm_resized,
                                                            output_size,
                                                            int8_input,
                                                            depth_out,
                                                            stable_mode,
                                                            external_preprocess_ms);
    }

    static thread_local LiteMonoRknnCache cache;
    if (!cache.ensure(rknn_path, stable_mode)) return false;
    t_model_load_ms = std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    t_init_query_ms = 0.0;
    stage_start = Clock::now();

    rknn_context ctx = cache.ctx;
    const rknn_input_output_num io_num = cache.io_num;
    rknn_tensor_attr input_attr = cache.input_attr;
    bool outputs_acquired = false;
    std::vector<rknn_output> outs;

    int ret = RKNN_SUCC;

    // Default to core 0 so mono/det/pose can be split across 0/1/2.
    (void)rknn_set_core_mask(ctx, lite_mono_core_mask_from_env());

    TensorShape model_in = parse_tensor_shape(input_attr);
    const int input_h = (model_in.h > 0) ? model_in.h : ir_norm_resized.rows;
    const int input_w = (model_in.w > 0) ? model_in.w : ir_norm_resized.cols;
    if (input_h <= 0 || input_w <= 0) {
        std::cerr << "[lite_mono_rknn] invalid input size: " << input_h << "x" << input_w << "\n";
        cache.reset();
        return false;
    }
    if (int8_input && input_attr.type == RKNN_TENSOR_FLOAT32) {
        std::cerr << "[lite_mono_rknn] warning: int8_input=true but model input type is FLOAT32, use FLOAT32\n";
    }

    cv::Mat ir_norm;
    if (ir_norm_resized.channels() != 1) {
        cv::cvtColor(ir_norm_resized, ir_norm, cv::COLOR_BGR2GRAY);
    } else if (ir_norm_resized.type() == CV_32FC1) {
        ir_norm = ir_norm_resized;
    } else if (ir_norm_resized.type() == CV_8UC1) {
        ir_norm_resized.convertTo(ir_norm, CV_32F, 1.0 / 255.0);
    } else if (ir_norm_resized.type() == CV_16UC1) {
        ir_norm_resized.convertTo(ir_norm, CV_32F, 1.0 / 65535.0);
    } else {
        ir_norm_resized.convertTo(ir_norm, CV_32F);
    }
    if (ir_norm.size() != cv::Size(input_w, input_h)) {
        cv::resize(ir_norm, ir_norm, cv::Size(input_w, input_h), 0, 0, cv::INTER_LINEAR);
    }
    cv::min(ir_norm, 1.0f, ir_norm);
    cv::max(ir_norm, 0.0f, ir_norm);
    t_preprocess_ms = external_preprocess_ms +
                      std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    stage_start = Clock::now();

    std::vector<float> input_f32;
    std::vector<int8_t> input_i8;
    std::vector<uint8_t> input_u8;
    const bool use_nhwc = (input_attr.fmt == RKNN_TENSOR_NHWC);

    rknn_input in{};
    in.index = 0;
    in.pass_through = 0;
    in.fmt = use_nhwc ? RKNN_TENSOR_NHWC : RKNN_TENSOR_NCHW;

    if (input_attr.type == RKNN_TENSOR_UINT8) {
        if (use_nhwc) {
            pack_input_nhwc_uint8(ir_norm, input_u8, input_attr.scale, input_attr.zp);
        } else {
            pack_input_nchw_uint8(ir_norm, input_u8, input_attr.scale, input_attr.zp);
        }
        in.type = RKNN_TENSOR_UINT8;
        in.size = static_cast<uint32_t>(input_u8.size());
        in.buf = input_u8.data();
    } else if (input_attr.type == RKNN_TENSOR_INT8) {
        if (use_nhwc) {
            pack_input_nhwc_int8(ir_norm, input_i8, input_attr.scale, input_attr.zp);
        } else {
            pack_input_nchw_int8(ir_norm, input_i8, input_attr.scale, input_attr.zp);
        }
        in.type = RKNN_TENSOR_INT8;
        in.size = static_cast<uint32_t>(input_i8.size());
        in.buf = input_i8.data();
    } else {
        if (use_nhwc) {
            pack_input_nhwc_float(ir_norm, input_f32);
        } else {
            pack_input_nchw_float(ir_norm, input_f32);
        }
        in.type = RKNN_TENSOR_FLOAT32;
        in.size = static_cast<uint32_t>(input_f32.size() * sizeof(float));
        in.buf = input_f32.data();
    }

    ret = rknn_inputs_set(ctx, 1, &in);
    if (ret != RKNN_SUCC) {
        std::cerr << "[lite_mono_rknn] inputs_set failed, ret=" << ret
                  << " (" << rknn_err_str(ret) << ")\n";
        cache.reset();
        return false;
    }
    t_inputs_set_ms = std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    stage_start = Clock::now();

    ret = rknn_run_with_retry(ctx, "lite_mono_rknn",
                              read_env_int_local("LITE_MONO_RKNN_RUN_RETRY", 1),
                              read_env_int_local("LITE_MONO_RKNN_RETRY_SLEEP_MS", 2));
    if (ret != RKNN_SUCC) {
        std::cerr << "[lite_mono_rknn] rknn_run failed, ret=" << ret
                  << " (" << rknn_err_str(ret) << ")\n";
        cache.reset();
        return false;
    }

    outs.resize(io_num.n_output);
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        outs[i].index = i;
        outs[i].want_float = 1;
        outs[i].is_prealloc = 0;
    }
    ret = rknn_outputs_get(ctx, io_num.n_output, outs.data(), nullptr);
    if (ret != RKNN_SUCC) {
        std::cerr << "[lite_mono_rknn] outputs_get failed, ret=" << ret
                  << " (" << rknn_err_str(ret) << ")\n";
        cache.reset();
        return false;
    }
    outputs_acquired = true;
    t_run_get_ms = std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    stage_start = Clock::now();

    if (outs[0].buf == nullptr || outs[0].size < sizeof(float)) {
        std::cerr << "[lite_mono_rknn] empty output tensor\n";
        rknn_outputs_release(ctx, io_num.n_output, outs.data());
        cache.reset();
        return false;
    }

    rknn_tensor_attr out_attr{};
    out_attr.index = 0;
    ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attr, sizeof(out_attr));
    if (ret != RKNN_SUCC) {
        std::memset(&out_attr, 0, sizeof(out_attr));
    }

    const float* out_data = static_cast<const float*>(outs[0].buf);
    const size_t out_elem = outs[0].size / sizeof(float);
    cv::Mat disp;
    try {
        disp = extract_disp_map(out_data, out_elem, out_attr, input_h, input_w);
    } catch (const std::exception& e) {
        std::cerr << "[lite_mono_rknn] parse output failed: " << e.what() << "\n";
        rknn_outputs_release(ctx, io_num.n_output, outs.data());
        cache.reset();
        return false;
    }

    cv::Mat disp_safe;
    cv::max(disp, 1e-6f, disp_safe);
    cv::Mat depth = 1.0f / disp_safe;
    const cv::Size final_size = (output_size.width > 0 && output_size.height > 0)
                                    ? output_size
                                    : cv::Size(ir_norm_resized.cols, ir_norm_resized.rows);
    cv::resize(depth, depth_out, final_size, 0, 0, cv::INTER_LINEAR);
    depth_out = depth_out.clone();
    t_postprocess_ms = std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
    stage_start = Clock::now();

    if (outputs_acquired) {
        rknn_outputs_release(ctx, io_num.n_output, outs.data());
    }

    t_release_destroy_ms = std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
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
}
