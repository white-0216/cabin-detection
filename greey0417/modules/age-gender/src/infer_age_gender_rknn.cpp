#include "infer_age_gender_rknn.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "rknn_api.h"

namespace {

constexpr int kDefaultInputW = 96;
constexpr int kDefaultInputH = 128;

bool load_model(const std::string& path, std::vector<uint8_t>& data) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        std::cerr << "[age-gender rknn] cannot open model file: " << path << std::endl;
        return false;
    }
    std::streamsize size = f.tellg();
    f.seekg(0, std::ios::beg);
    data.resize(static_cast<size_t>(size));
    if (!f.read(reinterpret_cast<char*>(data.data()), size)) {
        std::cerr << "[age-gender rknn] failed to read model file: " << path << std::endl;
        return false;
    }
    return true;
}

struct RknnClassifierCache {
    rknn_context ctx = 0;
    rknn_input_output_num io_num{};
    rknn_tensor_attr in_attr{};
    std::string model_path;
    bool logged = false;

    ~RknnClassifierCache() { reset(); }

    void reset() {
        if (ctx != 0) {
            rknn_destroy(ctx);
            ctx = 0;
        }
        io_num = rknn_input_output_num{};
        std::memset(&in_attr, 0, sizeof(in_attr));
        model_path.clear();
        logged = false;
    }

    bool ensure(const std::string& path, const char* tag) {
        if (ctx != 0 && model_path == path) return true;
        reset();

        std::vector<uint8_t> model_data;
        if (!load_model(path, model_data)) {
            return false;
        }
        if (rknn_init(&ctx, model_data.data(), static_cast<uint32_t>(model_data.size()), 0, nullptr) != RKNN_SUCC) {
            std::cerr << "[age-gender rknn] " << tag << " rknn_init failed" << std::endl;
            reset();
            return false;
        }
        if (rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)) != RKNN_SUCC || io_num.n_input < 1) {
            std::cerr << "[age-gender rknn] " << tag << " query in/out num failed" << std::endl;
            reset();
            return false;
        }
        std::memset(&in_attr, 0, sizeof(in_attr));
        in_attr.index = 0;
        if (rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr)) != RKNN_SUCC) {
            std::cerr << "[age-gender rknn] " << tag << " query input attr failed" << std::endl;
            reset();
            return false;
        }

        model_path = path;
        logged = false;
        std::cout << "[age-gender rknn] " << tag << " context loaded: " << model_path << std::endl;
        return true;
    }
};

RknnClassifierCache* ensure_rknn_cache(const std::string& model_path, const char* tag) {
    static thread_local std::unordered_map<std::string, RknnClassifierCache> caches;

    auto& cache = caches[model_path];
    if (!cache.ensure(model_path, tag)) {
        return nullptr;
    }
    return &cache;
}

rknn_tensor_format normalize_input_fmt(const rknn_tensor_attr& in_attr) {
    if (in_attr.fmt == RKNN_TENSOR_NCHW || in_attr.fmt == RKNN_TENSOR_NHWC) {
        return in_attr.fmt;
    }
    return RKNN_TENSOR_NCHW;
}

int infer_input_h(const rknn_tensor_attr& in_attr, rknn_tensor_format input_fmt) {
    if (in_attr.n_dims >= 4) {
        if (input_fmt == RKNN_TENSOR_NHWC && in_attr.dims[1] > 0) return in_attr.dims[1];
        if (input_fmt == RKNN_TENSOR_NCHW && in_attr.dims[2] > 0) return in_attr.dims[2];
    }
    return kDefaultInputH;
}

int infer_input_w(const rknn_tensor_attr& in_attr, rknn_tensor_format input_fmt) {
    if (in_attr.n_dims >= 4) {
        if (input_fmt == RKNN_TENSOR_NHWC && in_attr.dims[2] > 0) return in_attr.dims[2];
        if (input_fmt == RKNN_TENSOR_NCHW && in_attr.dims[3] > 0) return in_attr.dims[3];
    }
    return kDefaultInputW;
}

int infer_input_channels(const rknn_tensor_attr& in_attr, rknn_tensor_format input_fmt) {
    if (in_attr.n_dims >= 4) {
        if (input_fmt == RKNN_TENSOR_NHWC && in_attr.dims[3] > 0) return in_attr.dims[3];
        if (input_fmt == RKNN_TENSOR_NCHW && in_attr.dims[1] > 0) return in_attr.dims[1];
        if (in_attr.dims[1] == 1 || in_attr.dims[1] == 3) return in_attr.dims[1];
        if (in_attr.dims[3] == 1 || in_attr.dims[3] == 3) return in_attr.dims[3];
    }
    return 1;
}

std::vector<float> convert_u8_to_f32(const std::vector<uint8_t>& input_u8) {
    std::vector<float> out(input_u8.size());
    for (size_t i = 0; i < input_u8.size(); ++i) {
        out[i] = static_cast<float>(input_u8[i]);
    }
    return out;
}

bool prepare_gray_input_buffer(const cv::Mat& image,
                               int in_h,
                               int in_w,
                               int input_channels,
                               rknn_tensor_format input_fmt,
                               bool want_u8,
                               std::vector<uint8_t>& input_u8,
                               std::vector<float>& input_f32) {
    cv::Mat gray;
    if (image.channels() == 1) {
        gray = image;
    } else {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }

    cv::Mat resized;
    cv::resize(gray, resized, cv::Size(in_w, in_h), 0, 0, cv::INTER_LINEAR);
    if (!resized.isContinuous()) {
        resized = resized.clone();
    }

    const size_t plane = resized.total();
    if (input_channels == 1) {
        input_u8.assign(resized.data, resized.data + plane);
    } else if (input_channels == 3) {
        input_u8.resize(plane * 3);
        if (input_fmt == RKNN_TENSOR_NHWC) {
            const uint8_t* src = resized.ptr<uint8_t>();
            for (size_t i = 0; i < plane; ++i) {
                const uint8_t value = src[i];
                const size_t base = i * 3;
                input_u8[base + 0] = value;
                input_u8[base + 1] = value;
                input_u8[base + 2] = value;
            }
        } else {
            std::memcpy(input_u8.data(), resized.data, plane * sizeof(uint8_t));
            std::memcpy(input_u8.data() + plane, resized.data, plane * sizeof(uint8_t));
            std::memcpy(input_u8.data() + plane * 2, resized.data, plane * sizeof(uint8_t));
        }
    } else {
        std::cerr << "[age-gender rknn] unsupported input channels: " << input_channels << std::endl;
        return false;
    }

    if (!want_u8) {
        input_f32 = convert_u8_to_f32(input_u8);
    }
    return true;
}

struct PreparedGrayInput {
    int input_h{0};
    int input_w{0};
    int input_channels{0};
    rknn_tensor_format input_fmt{RKNN_TENSOR_NCHW};
    bool is_uint8{false};
    std::vector<uint8_t> input_u8;
    std::vector<float> input_f32;
};

AgeGenderRknnHeadResult top1_from_logits(const float* logits,
                                         int num_classes,
                                         const std::vector<std::string>& labels,
                                         const char* fallback_prefix) {
    AgeGenderRknnHeadResult result;
    if (!logits || num_classes <= 0) {
        return result;
    }

    std::vector<float> prob(static_cast<size_t>(num_classes));
    float maxlog = logits[0];
    for (int i = 1; i < num_classes; ++i) {
        maxlog = std::max(maxlog, logits[i]);
    }
    float sum = 0.f;
    for (int i = 0; i < num_classes; ++i) {
        prob[static_cast<size_t>(i)] = std::exp(logits[i] - maxlog);
        sum += prob[static_cast<size_t>(i)];
    }
    if (sum > 0.f) {
        for (auto& p : prob) p /= sum;
    }

    const auto max_it = std::max_element(prob.begin(), prob.end());
    const int idx = static_cast<int>(max_it - prob.begin());
    result.index = idx;
    result.probability = prob[static_cast<size_t>(idx)];
    if (idx >= 0 && idx < static_cast<int>(labels.size())) {
        result.label = labels[static_cast<size_t>(idx)];
    } else {
        result.label = std::string(fallback_prefix) + "_" + std::to_string(idx);
    }
    return result;
}

// CORAL-style ordinal regression decoding:
//   output has (num_classes - 1) threshold logits.
//   sigmoid → threshold_probs, then derive per-class probs.
AgeGenderRknnHeadResult ordinal_to_class_result(const float* logits,
                                                 int num_thresholds,
                                                 int num_classes,
                                                 const std::vector<std::string>& labels,
                                                 const char* fallback_prefix) {
    AgeGenderRknnHeadResult result;
    if (!logits || num_thresholds <= 0 || num_classes < 2) {
        return result;
    }

    // sigmoid of threshold logits
    std::vector<float> tp(static_cast<size_t>(num_thresholds));
    for (int i = 0; i < num_thresholds; ++i) {
        tp[static_cast<size_t>(i)] = 1.0f / (1.0f + std::exp(-logits[i]));
    }

    // class_probs[0] = 1 - tp[0]
    // class_probs[k] = tp[k-1] - tp[k]   for 1 <= k < num_thresholds
    // class_probs[last] = tp[last]
    std::vector<float> probs(static_cast<size_t>(num_classes));
    probs[0] = 1.0f - tp[0];
    for (int i = 1; i < num_thresholds; ++i) {
        probs[static_cast<size_t>(i)] = tp[static_cast<size_t>(i - 1)] - tp[static_cast<size_t>(i)];
    }
    probs[static_cast<size_t>(num_classes - 1)] = tp[static_cast<size_t>(num_thresholds - 1)];

    // clamp negatives and normalize
    float sum = 0.f;
    for (auto& p : probs) {
        if (p < 0.f) p = 0.f;
        sum += p;
    }
    if (sum > 1e-8f) {
        for (auto& p : probs) p /= sum;
    }

    // argmax
    const auto max_it = std::max_element(probs.begin(), probs.end());
    const int idx = static_cast<int>(max_it - probs.begin());
    result.index = idx;
    result.probability = probs[static_cast<size_t>(idx)];
    if (idx >= 0 && idx < static_cast<int>(labels.size())) {
        result.label = labels[static_cast<size_t>(idx)];
    } else {
        result.label = std::string(fallback_prefix) + "_" + std::to_string(idx);
    }
    return result;
}

bool prepare_input_for_cache(const cv::Mat& image,
                             RknnClassifierCache& cache,
                             const char* tag,
                             PreparedGrayInput& prepared) {
    rknn_tensor_attr in_attr = cache.in_attr;
    rknn_tensor_format input_fmt = normalize_input_fmt(in_attr);
    const int input_h = infer_input_h(in_attr, input_fmt);
    const int input_w = infer_input_w(in_attr, input_fmt);
    const int input_channels = infer_input_channels(in_attr, input_fmt);
    if (input_channels == 1) {
        input_fmt = RKNN_TENSOR_NHWC;
    }

    if (!cache.logged) {
        std::cout << "[age-gender rknn] " << tag
                  << " input type=" << in_attr.type
                  << " fmt=" << in_attr.fmt
                  << " qnt_type=" << in_attr.qnt_type
                  << " scale=" << in_attr.scale
                  << " zp=" << in_attr.zp
                  << " n_dims=" << in_attr.n_dims
                  << " dims=";
        for (int i = 0; i < static_cast<int>(in_attr.n_dims); ++i) {
            std::cout << in_attr.dims[i] << (i + 1 == static_cast<int>(in_attr.n_dims) ? "" : "x");
        }
        std::cout << " resolved=" << input_channels << "x" << input_h << "x" << input_w
                  << " outputs=" << cache.io_num.n_output << std::endl;
        cache.logged = true;
    }

    prepared = PreparedGrayInput{};
    prepared.input_h = input_h;
    prepared.input_w = input_w;
    prepared.input_channels = input_channels;
    prepared.input_fmt = input_fmt;
    prepared.is_uint8 = (in_attr.type == RKNN_TENSOR_UINT8 || in_attr.type == RKNN_TENSOR_INT8);

    if (!prepare_gray_input_buffer(
            image, input_h, input_w, input_channels, input_fmt,
            prepared.is_uint8, prepared.input_u8, prepared.input_f32)) {
        cache.reset();
        return false;
    }
    return true;
}

bool run_single_head_rknn(RknnClassifierCache& cache,
                          const PreparedGrayInput& prepared,
                          const std::vector<std::string>& labels,
                          const char* tag,
                          const char* fallback_prefix,
                          AgeGenderRknnHeadResult& result) {
    if (cache.io_num.n_output != 1) {
        std::cerr << "[age-gender rknn] " << tag
                  << " expected 1 output, got " << cache.io_num.n_output << std::endl;
        cache.reset();
        return false;
    }

    rknn_input input{};
    input.index = 0;
    input.fmt = prepared.input_fmt;
    if (prepared.is_uint8) {
        input.type = RKNN_TENSOR_UINT8;
        input.size = static_cast<uint32_t>(prepared.input_u8.size() * sizeof(uint8_t));
        input.buf = const_cast<uint8_t*>(prepared.input_u8.data());
    } else {
        input.type = RKNN_TENSOR_FLOAT32;
        input.size = static_cast<uint32_t>(prepared.input_f32.size() * sizeof(float));
        input.buf = const_cast<float*>(prepared.input_f32.data());
    }

    if (rknn_inputs_set(cache.ctx, 1, &input) != RKNN_SUCC) {
        std::cerr << "[age-gender rknn] " << tag << " rknn_inputs_set failed" << std::endl;
        cache.reset();
        return false;
    }
    if (rknn_run(cache.ctx, nullptr) != RKNN_SUCC) {
        std::cerr << "[age-gender rknn] " << tag << " rknn_run failed" << std::endl;
        cache.reset();
        return false;
    }

    std::vector<rknn_output> outputs(static_cast<size_t>(cache.io_num.n_output));
    for (auto& out : outputs) {
        out.want_float = 1;
        out.is_prealloc = 0;
    }
    if (rknn_outputs_get(cache.ctx, cache.io_num.n_output, outputs.data(), nullptr) != RKNN_SUCC) {
        std::cerr << "[age-gender rknn] " << tag << " rknn_outputs_get failed" << std::endl;
        cache.reset();
        return false;
    }

    bool ok = true;
    if (!outputs[0].buf || outputs[0].size == 0) {
        std::cerr << "[age-gender rknn] " << tag << " invalid output buffer" << std::endl;
        ok = false;
    } else {
        const float* logits = static_cast<const float*>(outputs[0].buf);
        const int num_outputs = static_cast<int>(outputs[0].size / sizeof(float));
        if (num_outputs <= 0) {
            std::cerr << "[age-gender rknn] " << tag << " invalid output size" << std::endl;
            ok = false;
        } else {
            // Detect ordinal regression: output has (num_labels - 1) elements
            const int num_labels = static_cast<int>(labels.size());
            if (num_labels >= 2 && num_outputs == num_labels - 1) {
                result = ordinal_to_class_result(logits, num_outputs, num_labels, labels, fallback_prefix);
            } else {
                result = top1_from_logits(logits, num_outputs, labels, fallback_prefix);
            }
        }
    }

    rknn_outputs_release(cache.ctx, cache.io_num.n_output, outputs.data());
    if (!ok) {
        cache.reset();
    }
    return ok;
}

bool infer_single_head_rknn(const std::string& model_path,
                            const cv::Mat& image,
                            const std::vector<std::string>& labels,
                            const char* tag,
                            const char* fallback_prefix,
                            AgeGenderRknnHeadResult& result) {
    RknnClassifierCache* cache = ensure_rknn_cache(model_path, tag);
    if (!cache) {
        return false;
    }

    PreparedGrayInput prepared;
    if (!prepare_input_for_cache(image, *cache, tag, prepared)) {
        return false;
    }
    return run_single_head_rknn(*cache, prepared, labels, tag, fallback_prefix, result);
}

}  // namespace

bool infer_age_gender_rknn(const std::string& age_model_path,
                           const std::string& gender_model_path,
                           const cv::Mat& image,
                           const std::vector<std::string>& age_labels,
                           const std::vector<std::string>& gender_labels,
                           const char* target,
                           AgeGenderRknnResult& result) {
    (void)target;
    if (image.empty()) {
        std::cerr << "[age-gender rknn] input image is empty" << std::endl;
        return false;
    }

    RknnClassifierCache* age_cache = ensure_rknn_cache(age_model_path, "age");
    if (!age_cache) {
        return false;
    }
    PreparedGrayInput age_input;
    if (!prepare_input_for_cache(image, *age_cache, "age", age_input)) {
        return false;
    }

    const bool age_ok = run_single_head_rknn(
        *age_cache, age_input, age_labels, "age", "age", result.age);
    if (!age_ok) {
        return false;
    }

    if (!gender_model_path.empty()) {
        RknnClassifierCache* gender_cache = ensure_rknn_cache(gender_model_path, "gender");
        if (!gender_cache) {
            return false;
        }

        const bool can_reuse_age_input =
            age_input.input_h == infer_input_h(gender_cache->in_attr, normalize_input_fmt(gender_cache->in_attr)) &&
            age_input.input_w == infer_input_w(gender_cache->in_attr, normalize_input_fmt(gender_cache->in_attr)) &&
            age_input.input_channels == infer_input_channels(gender_cache->in_attr, normalize_input_fmt(gender_cache->in_attr)) &&
            age_input.input_fmt == ((infer_input_channels(gender_cache->in_attr, normalize_input_fmt(gender_cache->in_attr)) == 1)
                                        ? RKNN_TENSOR_NHWC
                                        : normalize_input_fmt(gender_cache->in_attr)) &&
            age_input.is_uint8 ==
                (gender_cache->in_attr.type == RKNN_TENSOR_UINT8 || gender_cache->in_attr.type == RKNN_TENSOR_INT8);

        PreparedGrayInput gender_input;
        const PreparedGrayInput* gender_input_ptr = &age_input;
        if (!can_reuse_age_input) {
            if (!prepare_input_for_cache(image, *gender_cache, "gender", gender_input)) {
                return false;
            }
            gender_input_ptr = &gender_input;
        }

        const bool gender_ok = run_single_head_rknn(
            *gender_cache, *gender_input_ptr, gender_labels, "gender", "gender", result.gender);
        if (!gender_ok) {
            return false;
        }
    }
    return true;
}
