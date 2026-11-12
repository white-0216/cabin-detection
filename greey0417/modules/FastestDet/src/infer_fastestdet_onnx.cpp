#include "../../common/onnx_cpu_options.h"
#include "infer_fastestdet_onnx.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>

#include <onnxruntime_cxx_api.h>

namespace {

// constexpr int kInputWDefault = 480;
// constexpr int kInputHDefault = 480;
constexpr int kInputWDefault = 352;
constexpr int kInputHDefault = 352;
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float tanh_fast(float x) { return 2.f / (1.f + std::exp(-2 * x)) - 1.f; }

std::vector<std::string> load_labels(const std::string& path) {
    std::vector<std::string> names;
    if (path.empty()) return names;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (!line.empty()) names.push_back(line);
    }
    return names;
}

// Resize BGR -> CHW float32, /255.0
std::vector<float> preprocess_float(const cv::Mat& bgr, int input_w, int input_h) {
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(input_w, input_h), 0, 0, cv::INTER_AREA);
    std::vector<cv::Mat> ch(3);
    cv::split(resized, ch);
    const size_t plane = static_cast<size_t>(input_h) * static_cast<size_t>(input_w);
    std::vector<float> out(3 * plane);
    for (int c = 0; c < 3; ++c) {
        cv::Mat f;
        ch[c].convertTo(f, CV_32F, 1.f / 255.f);
        std::memcpy(out.data() + c * plane, f.data, plane * sizeof(float));
    }
    return out;
}

// Optional uint8 path (for completeness; ONNX model is float)
std::vector<uint8_t> preprocess_int8(const cv::Mat& bgr, int input_w, int input_h) {
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(input_w, input_h), 0, 0, cv::INTER_AREA);
    std::vector<cv::Mat> ch(3);
    cv::split(resized, ch);
    const size_t plane = static_cast<size_t>(input_h) * static_cast<size_t>(input_w);
    std::vector<uint8_t> out(3 * plane);
    for (int c = 0; c < 3; ++c) {
        std::memcpy(out.data() + c * plane, ch[c].data, plane * sizeof(uint8_t));
    }
    return out;
}

std::vector<FastestDet> nms(const std::vector<FastestDet>& dets, float iou_th) {
    std::vector<FastestDet> keep;
    auto sorted = dets;
    std::sort(sorted.begin(), sorted.end(),
              [](const FastestDet& a, const FastestDet& b) { return a.score > b.score; });
    std::vector<char> removed(sorted.size(), 0);
    for (size_t i = 0; i < sorted.size(); ++i) {
        if (removed[i]) continue;
        keep.push_back(sorted[i]);
        for (size_t j = i + 1; j < sorted.size(); ++j) {
            if (removed[j]) continue;
            float xx1 = std::max(sorted[i].x1, sorted[j].x1);
            float yy1 = std::max(sorted[i].y1, sorted[j].y1);
            float xx2 = std::min(sorted[i].x2, sorted[j].x2);
            float yy2 = std::min(sorted[i].y2, sorted[j].y2);
            float w = std::max(0.f, xx2 - xx1 + 1);
            float h = std::max(0.f, yy2 - yy1 + 1);
            float inter = w * h;
            float area1 = (sorted[i].x2 - sorted[i].x1 + 1) * (sorted[i].y2 - sorted[i].y1 + 1);
            float area2 = (sorted[j].x2 - sorted[j].x1 + 1) * (sorted[j].y2 - sorted[j].y1 + 1);
            float iou = inter / (area1 + area2 - inter);
            if (iou > iou_th) removed[j] = 1;
        }
    }
    return keep;
}

}  // namespace

bool infer_fastestdet_onnx(const std::string& onnx_path,
                           const cv::Mat& bgr_image,
                           const std::vector<std::string>& labels,
                           bool use_int8,
                           float conf_th,
                           std::vector<FastestDet>& results,
                           const std::string& save_path,
                           cv::Mat* vis_out) {
    results.clear();
    if (bgr_image.empty()) {
        std::cerr << "[fastestdet] input image is empty\n";
        return false;
    }

    try {
        static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "fastestdet");
        static thread_local std::unique_ptr<Ort::Session> session;
        static thread_local std::string session_model_path;
        if (!session || session_model_path != onnx_path) {
            Ort::SessionOptions opts;
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            configure_onnx_cpu(opts);
            session = std::make_unique<Ort::Session>(env, onnx_path.c_str(), opts);
            session_model_path = onnx_path;
            std::cout << "[fastestdet] onnx session loaded: " << session_model_path << std::endl;
        }
        Ort::AllocatorWithDefaultOptions allocator;

        auto in_name_alloc = session->GetInputNameAllocated(0, allocator);
        auto out_name_alloc = session->GetOutputNameAllocated(0, allocator);
        const char* input_name = in_name_alloc.get();
        const char* output_name = out_name_alloc.get();

        // prepare input
        auto in_shape = session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        int input_h = (in_shape.size() > 2 && in_shape[2] > 0) ? static_cast<int>(in_shape[2]) : kInputHDefault;
        int input_w = (in_shape.size() > 3 && in_shape[3] > 0) ? static_cast<int>(in_shape[3]) : kInputWDefault;
        std::vector<int64_t> input_shape{1, 3, input_h, input_w};
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<Ort::Value> input_tensors;
        std::vector<uint8_t> input_u8;
        std::vector<float> input_f32;
        if (use_int8) {
            input_u8 = preprocess_int8(bgr_image, input_w, input_h);
            input_tensors.emplace_back(
                Ort::Value::CreateTensor<uint8_t>(mem_info, input_u8.data(), input_u8.size(),
                                                  input_shape.data(), input_shape.size()));
        } else {
            input_f32 = preprocess_float(bgr_image, input_w, input_h);
            input_tensors.emplace_back(
                Ort::Value::CreateTensor<float>(mem_info, input_f32.data(), input_f32.size(),
                                                input_shape.data(), input_shape.size()));
        }

        std::array<const char*, 1> input_names{input_name};
        std::array<const char*, 1> output_names{output_name};
        auto outputs = session->Run(Ort::RunOptions{nullptr},
                                    input_names.data(), input_tensors.data(), input_tensors.size(),
                                    output_names.data(), output_names.size());

        auto& out = outputs.front();
        auto info = out.GetTensorTypeAndShapeInfo();
        auto dims = info.GetShape();
        // Expect [1, C, H, W]
        if (dims.size() != 4) {
            std::cerr << "[fastestdet] unexpected output dims\n";
            return false;
        }
        int C = static_cast<int>(dims[1]);
        int H = static_cast<int>(dims[2]);
        int W = static_cast<int>(dims[3]);
        const int num_classes = C - 5;
        if (num_classes <= 0) {
            std::cerr << "[fastestdet] channel count too small: " << C << "\n";
            return false;
        }
        const float* feat = out.GetTensorData<float>();

        // decode
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                auto idx = [=](int c) { return (c * H + h) * W + w; };
                float obj = feat[idx(0)];
                // find best class
                float cls_score = feat[idx(5)];
                int cls_id = 0;
                for (int c = 1; c < num_classes; ++c) {
                    float v = feat[idx(5 + c)];
                    if (v > cls_score) {
                        cls_score = v;
                        cls_id = c;
                    }
                }
                float score = std::pow(obj, 0.6f) * std::pow(cls_score, 0.4f);
                if (score < conf_th) continue;

                float x_off = tanh_fast(feat[idx(1)]);
                float y_off = tanh_fast(feat[idx(2)]);
                float bw = sigmoid(feat[idx(3)]);
                float bh = sigmoid(feat[idx(4)]);
                float cx = (w + x_off) / W;
                float cy = (h + y_off) / H;

                int x1 = static_cast<int>((cx - 0.5f * bw) * bgr_image.cols);
                int y1 = static_cast<int>((cy - 0.5f * bh) * bgr_image.rows);
                int x2 = static_cast<int>((cx + 0.5f * bw) * bgr_image.cols);
                int y2 = static_cast<int>((cy + 0.5f * bh) * bgr_image.rows);
                results.push_back({x1, y1, x2, y2, score, cls_id});
            }
        }

        results = nms(results, 0.45f);

        if (vis_out || !save_path.empty()) {
            cv::Mat vis = bgr_image.clone();
            for (const auto& d : results) {
                cv::rectangle(vis, cv::Point(d.x1, d.y1), cv::Point(d.x2, d.y2),
                              cv::Scalar(0, 255, 255), 2);
                std::string lbl = (d.cls < (int)labels.size()) ? labels[d.cls]
                                                               : std::to_string(d.cls);
                cv::putText(vis, lbl + ":" + cv::format("%.2f", d.score),
                            cv::Point(d.x1, d.y1 - 5),
                            cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
            }
            if (vis_out) *vis_out = vis;
            if (!save_path.empty()) cv::imwrite(save_path, vis);
        }
    } catch (const Ort::Exception& e) {
        std::cerr << "[fastestdet] onnxruntime error: " << e.what() << std::endl;
        return false;
    }

    return true;
}

bool infer_fastestdet_onnx_from_path(const std::string& onnx_path,
                                     const std::string& image_path,
                                     const std::string& labels_path,
                                     bool use_int8,
                                     float conf_th,
                                     std::vector<FastestDet>& results,
                                     const std::string& save_path) {
    cv::Mat img = cv::imread(image_path);
    if (img.empty()) {
        std::cerr << "[fastestdet] failed to read image: " << image_path << std::endl;
        return false;
    }
    auto labels = load_labels(labels_path);
    return infer_fastestdet_onnx(onnx_path, img, labels, use_int8, conf_th, results, save_path, nullptr);
}
