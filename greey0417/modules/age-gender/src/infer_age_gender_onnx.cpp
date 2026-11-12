#include "../../common/onnx_cpu_options.h"
#include "infer_age_gender_onnx.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <unordered_map>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace {

constexpr int kDefaultInputW = 96;
constexpr int kDefaultInputH = 128;
constexpr float kGrayMean = 0.3556f;
constexpr float kGrayStd = 0.2785f;

struct OnnxClassifierSession {
    std::unique_ptr<Ort::Session> session;
    std::string model_path;
    bool is_ordinal{false};
    int num_classes{0};

    void reset() {
        session.reset();
        model_path.clear();
        is_ordinal = false;
        num_classes = 0;
    }

    bool ensure(const std::string& path, Ort::Env& env, const char* tag) {
        if (session && model_path == path) {
            return true;
        }

        reset();

        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        configure_onnx_cpu(opts);
        session = std::make_unique<Ort::Session>(env, path.c_str(), opts);

        model_path = path;

        // Read ONNX metadata to detect ordinal regression models
        auto metadata = session->GetModelMetadata();
        Ort::AllocatorWithDefaultOptions alloc;
        {
            auto val = metadata.LookupCustomMetadataMapAllocated("age_output_type", alloc);
            if (val) {
                is_ordinal = (std::string(val.get()) == "ordinal_logits");
            }
        }
        {
            auto val = metadata.LookupCustomMetadataMapAllocated("age_num_classes", alloc);
            if (val) {
                num_classes = std::atoi(val.get());
            }
        }

        std::cout << "[age-gender onnx] " << tag
                  << " session loaded: " << model_path
                  << " input=3x" << kDefaultInputH << "x" << kDefaultInputW
                  << (is_ordinal ? " ordinal(num_classes=" + std::to_string(num_classes) + ")" : "")
                  << std::endl;
        return true;
    }
};

OnnxClassifierSession* ensure_session_onnx(const std::string& model_path, const char* tag) {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "age_gender_cls");
    static thread_local std::unordered_map<std::string, OnnxClassifierSession> sessions;

    auto& session_cache = sessions[model_path];
    if (!session_cache.ensure(model_path, env, tag)) {
        return nullptr;
    }
    return &session_cache;
}

std::vector<float> preprocess_gray3_input(const cv::Mat& image, int in_h, int in_w) {
    cv::Mat gray;
    if (image.channels() == 1) {
        gray = image;
    } else {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }

    cv::Mat resized;
    cv::resize(gray, resized, cv::Size(in_w, in_h), 0, 0, cv::INTER_LINEAR);

    cv::Mat f32;
    resized.convertTo(f32, CV_32F, 1.0f / 255.0f);
    f32 = (f32 - kGrayMean) / kGrayStd;
    if (!f32.isContinuous()) {
        f32 = f32.clone();
    }

    const size_t plane = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
    std::vector<float> out(plane * 3);
    std::memcpy(out.data(), f32.data, plane * sizeof(float));
    std::memcpy(out.data() + plane, f32.data, plane * sizeof(float));
    std::memcpy(out.data() + plane * 2, f32.data, plane * sizeof(float));
    return out;
}

AgeGenderHeadResult top1_from_logits(const float* logits,
                                     size_t n,
                                     const std::vector<std::string>& labels,
                                     const char* fallback_prefix) {
    AgeGenderHeadResult out;
    if (!logits || n == 0) {
        return out;
    }

    size_t best = 0;
    float maxv = logits[0];
    for (size_t i = 1; i < n; ++i) {
        if (logits[i] > maxv) {
            maxv = logits[i];
            best = i;
        }
    }

    float sum = 0.f;
    for (size_t i = 0; i < n; ++i) {
        sum += std::exp(logits[i] - maxv);
    }

    out.index = static_cast<int>(best);
    out.probability = (sum > 0.f) ? (1.0f / sum) : 0.f;
    if (best < labels.size()) {
        out.label = labels[best];
    } else {
        out.label = std::string(fallback_prefix) + "_" + std::to_string(best);
    }
    return out;
}

// CORAL-style ordinal regression decoding:
//   output has (num_classes - 1) threshold logits.
//   sigmoid → threshold_probs, then derive per-class probs.
AgeGenderHeadResult ordinal_to_class_result(const float* logits,
                                             size_t num_thresholds,
                                             int num_classes,
                                             const std::vector<std::string>& labels,
                                             const char* fallback_prefix) {
    AgeGenderHeadResult out;
    if (!logits || num_thresholds == 0 || num_classes < 2) {
        return out;
    }

    // sigmoid of threshold logits
    std::vector<float> tp(num_thresholds);
    for (size_t i = 0; i < num_thresholds; ++i) {
        tp[i] = 1.0f / (1.0f + std::exp(-logits[i]));
    }

    // class_probs[0] = 1 - tp[0]
    // class_probs[k] = tp[k-1] - tp[k]   for 1 <= k < num_thresholds
    // class_probs[last] = tp[last]
    std::vector<float> probs(static_cast<size_t>(num_classes));
    probs[0] = 1.0f - tp[0];
    for (size_t i = 1; i < num_thresholds; ++i) {
        probs[i] = tp[i - 1] - tp[i];
    }
    probs[num_classes - 1] = tp[num_thresholds - 1];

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
    size_t best = 0;
    for (size_t i = 1; i < probs.size(); ++i) {
        if (probs[i] > probs[best]) best = i;
    }

    out.index = static_cast<int>(best);
    out.probability = probs[best];
    if (best < labels.size()) {
        out.label = labels[best];
    } else {
        out.label = std::string(fallback_prefix) + "_" + std::to_string(best);
    }
    return out;
}

bool infer_single_head_onnx_preprocessed(const std::string& model_path,
                                         const std::vector<float>& input_f32,
                                         const std::vector<std::string>& labels,
                                         const char* tag,
                                         const char* fallback_prefix,
                                         AgeGenderHeadResult& result) {
    OnnxClassifierSession* session_cache = ensure_session_onnx(model_path, tag);
    if (!session_cache) {
        return false;
    }

    if (session_cache->session->GetOutputCount() != 1) {
        std::cerr << "[age-gender onnx] " << tag
                  << " expected 1 output, got " << session_cache->session->GetOutputCount() << std::endl;
        return false;
    }

    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name_alloc = session_cache->session->GetInputNameAllocated(0, allocator);
    auto output_name_alloc = session_cache->session->GetOutputNameAllocated(0, allocator);
    const char* input_name = input_name_alloc.get();
    const char* output_name = output_name_alloc.get();

    std::vector<int64_t> input_shape{1, 3, kDefaultInputH, kDefaultInputW};
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto input_tensor = Ort::Value::CreateTensor<float>(
        mem_info, const_cast<float*>(input_f32.data()), input_f32.size(),
        input_shape.data(), input_shape.size());

    const char* input_names[] = {input_name};
    const char* output_names[] = {output_name};
    auto outputs = session_cache->session->Run(
        Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
    if (outputs.size() != 1) {
        std::cerr << "[age-gender onnx] " << tag
                  << " runtime returned " << outputs.size() << " outputs" << std::endl;
        return false;
    }

    const auto out_info = outputs[0].GetTensorTypeAndShapeInfo();
    const size_t out_count = out_info.GetElementCount();
    if (out_count == 0 || out_count > 1024) {
        std::cerr << "[age-gender onnx] " << tag << " invalid output element count" << std::endl;
        return false;
    }

    const float* logits = outputs[0].GetTensorData<float>();
    if (session_cache->is_ordinal && session_cache->num_classes >= 2) {
        result = ordinal_to_class_result(logits, out_count, session_cache->num_classes, labels, fallback_prefix);
    } else {
        result = top1_from_logits(logits, out_count, labels, fallback_prefix);
    }
    return true;
}

bool infer_single_head_onnx(const std::string& model_path,
                            const cv::Mat& image,
                            const std::vector<std::string>& labels,
                            const char* tag,
                            const char* fallback_prefix,
                            AgeGenderHeadResult& result) {
    const std::vector<float> input_f32 = preprocess_gray3_input(image, kDefaultInputH, kDefaultInputW);
    return infer_single_head_onnx_preprocessed(
        model_path, input_f32, labels, tag, fallback_prefix, result);
}

}  // namespace

bool infer_age_gender_onnx(const std::string& age_onnx_path,
                           const std::string& gender_onnx_path,
                           const cv::Mat& image,
                           const std::vector<std::string>& age_labels,
                           const std::vector<std::string>& gender_labels,
                           AgeGenderOnnxResult& result,
                           const std::string& save_path,
                           cv::Mat* vis_out) {
    if (image.empty()) {
        std::cerr << "[age-gender onnx] input image is empty" << std::endl;
        return false;
    }

    try {
        const std::vector<float> input_f32 = preprocess_gray3_input(image, kDefaultInputH, kDefaultInputW);

        const bool age_ok = infer_single_head_onnx_preprocessed(
            age_onnx_path, input_f32, age_labels, "age", "age", result.age);
        if (!age_ok) {
            return false;
        }

        bool gender_ok = false;
        if (!gender_onnx_path.empty()) {
            gender_ok = infer_single_head_onnx_preprocessed(
                gender_onnx_path, input_f32, gender_labels, "gender", "gender", result.gender);
            if (!gender_ok) {
                return false;
            }
        }

        if (vis_out || !save_path.empty()) {
            cv::Mat vis;
            if (image.channels() == 1) {
                cv::cvtColor(image, vis, cv::COLOR_GRAY2BGR);
            } else {
                vis = image.clone();
            }
            const std::string text = "age=" + result.age.label + " " + cv::format("%.2f", result.age.probability) +
                                     " gender=" + result.gender.label + " " + cv::format("%.2f", result.gender.probability);
            cv::putText(vis, text, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX,
                        0.65, cv::Scalar(0, 255, 0), 2);
            if (vis_out) {
                *vis_out = vis;
            }
            if (!save_path.empty()) {
                cv::imwrite(save_path, vis);
            }
        }
    } catch (const Ort::Exception& e) {
        std::cerr << "[age-gender onnx] runtime error: " << e.what() << std::endl;
        return false;
    } catch (const std::exception& e) {
        std::cerr << "[age-gender onnx] exception: " << e.what() << std::endl;
        return false;
    }

    return true;
}
