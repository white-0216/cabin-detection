#include "infer_mobilenetv3_onnx.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <unordered_map>

#include <onnxruntime_cxx_api.h>

namespace {

constexpr int kDefaultInputW = 96;
constexpr int kDefaultInputH = 128;
// constexpr float kMean = 0.42f;
// constexpr float kStd = 0.26f;
// mean=[0.3556], std=[0.2785])
constexpr float kMean = 0.3556f;
constexpr float kStd = 0.2785f;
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

void get_input_hw(int& h, int& w) {
    h = kDefaultInputH;
    w = kDefaultInputW;
}

std::vector<float> preprocess(const cv::Mat& bgr, int in_h, int in_w) {
    cv::Mat gray;
    if (bgr.channels() == 1) {
        gray = bgr;
    } else {
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    }
    cv::Mat resized;
    cv::resize(gray, resized, cv::Size(in_w, in_h), 0, 0, cv::INTER_AREA);
    cv::Mat f32;
    resized.convertTo(f32, CV_32F, 1.0f / 255.0f);
    f32 = (f32 - kMean) / kStd;
    if (!f32.isContinuous()) {
        f32 = f32.clone();
    }
    const size_t plane = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
    std::vector<float> out(plane);
    std::memcpy(out.data(), f32.data, plane * sizeof(float));
    return out;  // NCHW (1x1xH x W)
}

std::pair<int, float> top1_from_logits(const float* logits, size_t n) {
    if (n == 0) return {-1, 0.f};
    int best = 0;
    float maxv = logits[0];
    for (size_t i = 1; i < n; ++i) {
        if (logits[i] > maxv) {
            maxv = logits[i];
            best = static_cast<int>(i);
        }
    }
    // compute softmax prob only for the top-1 (numerically stable)
    float sum = 0.f;
    for (size_t i = 0; i < n; ++i) {
        sum += std::exp(logits[i] - maxv);
    }
    float prob = (sum > 0.f) ? (1.0f / sum) : 0.f;
    return {best, prob};
}

}  // namespace

bool infer_mobilenetv3_onnx(const std::string& onnx_path,
                            const cv::Mat& bgr_image,
                            const std::vector<std::string>& labels,
                            MobilenetV3OnnxResult& result,
                            const std::string& save_path,
                            cv::Mat* vis_out) {
    if (bgr_image.empty()) {
        std::cerr << "[mobilenetv3 onnx] input image is empty\n";
        return false;
    }

    try {
        static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "mobilenetv3_cls");
        static thread_local std::unordered_map<std::string, std::unique_ptr<Ort::Session>> sessions;

        std::cerr << "[mobilenetv3 onnx] step=prepare model=" << onnx_path
                  << " img=" << bgr_image.cols << "x" << bgr_image.rows
                  << " ch=" << bgr_image.channels()
                  << " labels=" << labels.size() << std::endl;

        auto& session = sessions[onnx_path];
        if (!session) {
            Ort::SessionOptions opts;
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            std::cerr << "[mobilenetv3 onnx] step=session_create" << std::endl;
            session = std::make_unique<Ort::Session>(env, onnx_path.c_str(), opts);
            std::cerr << "[mobilenetv3 onnx] step=session_ok" << std::endl;
        } else {
            std::cerr << "[mobilenetv3 onnx] step=session_reuse" << std::endl;
        }

        Ort::AllocatorWithDefaultOptions allocator;

        std::cerr << "[mobilenetv3 onnx] step=get_input_name" << std::endl;
        auto in_name_alloc = session->GetInputNameAllocated(0, allocator);
        const char* input_name = in_name_alloc.get();
        std::cerr << "[mobilenetv3 onnx] step=get_input_name_ok name=" << input_name << std::endl;

        std::cerr << "[mobilenetv3 onnx] step=get_output_name" << std::endl;
        auto out_name_alloc = session->GetOutputNameAllocated(0, allocator);
        const char* output_name = out_name_alloc.get();
        std::cerr << "[mobilenetv3 onnx] step=get_output_name_ok name=" << output_name << std::endl;

        int in_h = kDefaultInputH;
        int in_w = kDefaultInputW;
        get_input_hw(in_h, in_w);
        std::cerr << "[mobilenetv3 onnx] step=use_hxw " << in_h << "x" << in_w << std::endl;

        std::cerr << "[mobilenetv3 onnx] step=preprocess" << std::endl;
        std::vector<int64_t> input_shape{1, 1, in_h, in_w};
        std::vector<float> input_f32 = preprocess(bgr_image, in_h, in_w);
        std::cerr << "[mobilenetv3 onnx] step=preprocess_ok size=" << input_f32.size() << std::endl;

        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::cerr << "[mobilenetv3 onnx] step=create_tensor" << std::endl;
        auto input_tensor = Ort::Value::CreateTensor<float>(
            mem_info, input_f32.data(), input_f32.size(), input_shape.data(), input_shape.size());
        std::cerr << "[mobilenetv3 onnx] step=create_tensor_ok" << std::endl;

        std::array<const char*, 1> input_names{input_name};
        std::array<const char*, 1> output_names{output_name};

        std::cerr << "[mobilenetv3 onnx] step=run" << std::endl;
        auto outputs = session->Run(Ort::RunOptions{nullptr},
                                    input_names.data(), &input_tensor, 1,
                                    output_names.data(), 1);
        std::cerr << "[mobilenetv3 onnx] step=run_ok" << std::endl;

        auto& out = outputs.front();
        size_t out_elems = out.GetTensorTypeAndShapeInfo().GetElementCount();
        std::cerr << "[mobilenetv3 onnx] step=out_elems " << out_elems << std::endl;
        if (out_elems == 0) {
            std::cerr << "[mobilenetv3 onnx] invalid output shape\n";
            return false;
        }
        const float* logits = out.GetTensorData<float>();
        auto top1 = top1_from_logits(logits, out_elems);
        int idx = top1.first;
        float conf = top1.second;
        if (idx < 0) {
            std::cerr << "[mobilenetv3 onnx] invalid output\n";
            return false;
        }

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
        std::cerr << "[mobilenetv3 onnx] runtime error: " << e.what() << std::endl;
        return false;
    } catch (const std::exception& e) {
        std::cerr << "[mobilenetv3 onnx] exception: " << e.what() << std::endl;
        return false;
    }

    return true;
}

bool infer_mobilenetv3_onnx_from_path(const std::string& onnx_path,
                                      const std::string& image_path,
                                      const std::string& labels_path,
                                      const std::string& save_path,
                                      MobilenetV3OnnxResult& result) {
    cv::Mat bgr = cv::imread(image_path);
    if (bgr.empty()) {
        std::cerr << "[mobilenetv3 onnx] failed to read image: " << image_path << std::endl;
        return false;
    }
    auto labels = load_labels(labels_path);
    return infer_mobilenetv3_onnx(onnx_path, bgr, labels, result, save_path, nullptr);
}
