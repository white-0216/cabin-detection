#include "infer_belt_onnx.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>

#include <onnxruntime_cxx_api.h>

namespace {

constexpr int kInputW = 320;
constexpr int kInputH = 240;
constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kStd[3]  = {0.229f, 0.224f, 0.225f};

std::vector<std::string> load_labels(const std::string& path) {
    std::vector<std::string> labels;
    if (path.empty()) return labels;

    std::ifstream f(path);
    if (!f.is_open()) return labels;

    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
            line.pop_back();
        }
        if (!line.empty()) labels.push_back(line);
    }
    return labels;
}

std::vector<float> preprocess_float(const cv::Mat& img_rgb, bool input_is_rgb) {
    cv::Mat resized, rgb, f32;
    cv::resize(img_rgb, resized, cv::Size(kInputW, kInputH), 0, 0, cv::INTER_AREA);
    if (input_is_rgb) {
        rgb = resized;
    } else {
        cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    }
    rgb.convertTo(f32, CV_32FC3, 1.0f / 255.0f);

    std::vector<cv::Mat> ch(3);
    cv::split(f32, ch);
    for (int c = 0; c < 3; ++c) {
        ch[c] = (ch[c] - kMean[c]) / kStd[c];
    }

    const size_t plane = static_cast<size_t>(kInputH) * static_cast<size_t>(kInputW);
    std::vector<float> out(3 * plane);
    for (int c = 0; c < 3; ++c) {
        std::memcpy(out.data() + c * plane, ch[c].data, plane * sizeof(float));
    }
    return out;  // NCHW float32
}

std::vector<uint8_t> preprocess_int8(const cv::Mat& img_rgb, bool input_is_rgb) {
    cv::Mat resized, rgb;
    cv::resize(img_rgb, resized, cv::Size(kInputW, kInputH), 0, 0, cv::INTER_AREA);
    if (input_is_rgb) {
        rgb = resized;
    } else {
        cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    }

    std::vector<cv::Mat> ch(3);
    cv::split(rgb, ch);
    const size_t plane = static_cast<size_t>(kInputH) * static_cast<size_t>(kInputW);
    std::vector<uint8_t> out(3 * plane);
    for (int c = 0; c < 3; ++c) {
        std::memcpy(out.data() + c * plane, ch[c].data, plane * sizeof(uint8_t));
    }
    return out;  // NCHW uint8
}

std::vector<float> softmax(const float* logits, size_t n) {
    if (n == 0) return {};
    float maxv = logits[0];
    for (size_t i = 1; i < n; ++i) maxv = std::max(maxv, logits[i]);

    std::vector<float> prob(n);
    float sum = 0.f;
    for (size_t i = 0; i < n; ++i) {
        prob[i] = std::exp(logits[i] - maxv);
        sum += prob[i];
    }
    if (sum <= 0.f) return prob;
    for (auto& p : prob) p /= sum;
    return prob;
}

}  // namespace

bool infer_belt_onnx(const std::string& onnx_path,
                     const cv::Mat& bgr_image,
                     const std::vector<std::string>& labels,
                     bool use_int8,
                     bool input_is_rgb,
                     BeltOnnxResult& result,
                     const std::string& save_path,
                     cv::Mat* vis_out) {
    if (bgr_image.empty()) {
        std::cerr << "[onnx] input image is empty\n";
        return false;
    }

    try {
        static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "belt_cls");
        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        Ort::Session session(env, onnx_path.c_str(), opts);
        Ort::AllocatorWithDefaultOptions allocator;

        auto in_name_alloc = session.GetInputNameAllocated(0, allocator);
        auto out_name_alloc = session.GetOutputNameAllocated(0, allocator);
        const char* input_name = in_name_alloc.get();
        const char* output_name = out_name_alloc.get();

        std::vector<int64_t> input_shape{1, 3, kInputH, kInputW};
        std::vector<Ort::Value> input_tensors;
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<uint8_t> input_u8;
        std::vector<float> input_f32;

        if (use_int8) {
            input_u8 = preprocess_int8(bgr_image, input_is_rgb);
            input_tensors.emplace_back(
                Ort::Value::CreateTensor<uint8_t>(mem_info, input_u8.data(), input_u8.size(),
                                                  input_shape.data(), input_shape.size()));
        } else {
            input_f32 = preprocess_float(bgr_image, input_is_rgb);
            input_tensors.emplace_back(
                Ort::Value::CreateTensor<float>(mem_info, input_f32.data(), input_f32.size(),
                                                input_shape.data(), input_shape.size()));
        }

        std::array<const char*, 1> input_names{input_name};
        std::array<const char*, 1> output_names{output_name};

        auto outputs = session.Run(Ort::RunOptions{nullptr},
                                   input_names.data(), input_tensors.data(), input_tensors.size(),
                                   output_names.data(), output_names.size());

        auto& out = outputs.front();
        auto type_info = out.GetTensorTypeAndShapeInfo();
        size_t out_elems = type_info.GetElementCount();
        const float* logits = out.GetTensorData<float>();

        auto prob = softmax(logits, out_elems);
        if (prob.empty()) {
            std::cerr << "[onnx] invalid output\n";
            return false;
        }

        auto it = std::max_element(prob.begin(), prob.end());
        int idx = static_cast<int>(it - prob.begin());
        float conf = *it;

        std::string label = std::to_string(idx);
        if (!labels.empty() && idx < static_cast<int>(labels.size())) {
            label = labels[idx];
        }

        result.index = idx;
        result.label = label;
        result.probability = conf;

        if (vis_out || !save_path.empty()) {
            cv::Mat vis = bgr_image.clone();
            cv::putText(vis, label + ":" + cv::format("%.3f", conf),
                        cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX,
                        1.0, cv::Scalar(0, 255, 0), 2);
            if (vis_out) *vis_out = vis;
            if (!save_path.empty()) {
                cv::imwrite(save_path, vis);
            }
        }
    } catch (const Ort::Exception& e) {
        std::cerr << "[onnx] runtime error: " << e.what() << std::endl;
        return false;
    }

    return true;
}

bool infer_belt_onnx_from_path(const std::string& onnx_path,
                               const std::string& image_path,
                               const std::string& labels_path,
                               bool use_int8,
                               bool input_is_rgb,
                               const std::string& save_path,
                               BeltOnnxResult& result) {
    cv::Mat bgr = cv::imread(image_path);
    if (bgr.empty()) {
        std::cerr << "[onnx] failed to read image: " << image_path << std::endl;
        return false;
    }
    auto labels = load_labels(labels_path);
    return infer_belt_onnx(onnx_path, bgr, labels, use_int8, input_is_rgb, result, save_path, nullptr);
}
