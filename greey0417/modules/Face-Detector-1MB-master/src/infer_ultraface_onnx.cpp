#include "infer_ultraface_onnx.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "../example/ultraface_common.h"

namespace {

constexpr int kDefaultInputW = 320;
constexpr int kDefaultInputH = 240;

bool normalize_output(const std::vector<int64_t>& dims,
                      const float* data,
                      size_t num_priors,
                      int channel_dim,
                      std::vector<float>& out) {
    std::vector<float> normalized;
    if (!ultraface::NormalizeOutputLayout(dims, data, num_priors, channel_dim, normalized)) {
        return false;
    }
    out = std::move(normalized);
    return true;
}

void get_input_layout(Ort::Session& session, int& input_h, int& input_w, bool& use_nhwc) {
    input_h = kDefaultInputH;
    input_w = kDefaultInputW;
    use_nhwc = false;

    const std::vector<int64_t> input_shape =
        session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (input_shape.size() != 4) return;

    if (input_shape[1] == 3) {
        if (input_shape[2] > 0) input_h = static_cast<int>(input_shape[2]);
        if (input_shape[3] > 0) input_w = static_cast<int>(input_shape[3]);
        use_nhwc = false;
        return;
    }
    if (input_shape[3] == 3) {
        if (input_shape[1] > 0) input_h = static_cast<int>(input_shape[1]);
        if (input_shape[2] > 0) input_w = static_cast<int>(input_shape[2]);
        use_nhwc = true;
    }
}

bool extract_outputs(Ort::Session& session,
                     const std::vector<Ort::Value>& outputs,
                     size_t num_priors,
                     std::vector<float>& out_scores,
                     std::vector<float>& out_boxes) {
    out_scores.clear();
    out_boxes.clear();

    Ort::AllocatorWithDefaultOptions allocator;
    for (size_t i = 0; i < outputs.size(); ++i) {
        const auto info = outputs[i].GetTensorTypeAndShapeInfo();
        const std::vector<int64_t> dims = info.GetShape();
        const float* data = outputs[i].GetTensorData<float>();
        const std::string name = ultraface::ToLower(session.GetOutputNameAllocated(i, allocator).get());

        if (out_scores.empty() &&
            (name.find("score") != std::string::npos || name.find("conf") != std::string::npos) &&
            normalize_output(dims, data, num_priors, ultraface::kNumClasses, out_scores)) {
            continue;
        }
        if (out_boxes.empty() &&
            (name.find("box") != std::string::npos || name.find("loc") != std::string::npos) &&
            normalize_output(dims, data, num_priors, 4, out_boxes)) {
            continue;
        }
    }

    for (const auto& output : outputs) {
        const auto info = output.GetTensorTypeAndShapeInfo();
        const std::vector<int64_t> dims = info.GetShape();
        const float* data = output.GetTensorData<float>();

        if (out_scores.empty() &&
            normalize_output(dims, data, num_priors, ultraface::kNumClasses, out_scores)) {
            continue;
        }
        if (out_boxes.empty() && normalize_output(dims, data, num_priors, 4, out_boxes)) {
            continue;
        }
    }

    return !out_scores.empty() && !out_boxes.empty();
}

std::vector<UltraFaceResult> convert_results(const std::vector<ultraface::Detection>& detections) {
    std::vector<UltraFaceResult> out;
    out.reserve(detections.size());
    for (const auto& det : detections) {
        out.push_back(UltraFaceResult{det.box, det.score, det.label_id});
    }
    return out;
}

std::vector<ultraface::Detection> convert_detections(const std::vector<UltraFaceResult>& results) {
    std::vector<ultraface::Detection> out;
    out.reserve(results.size());
    for (const auto& det : results) {
        out.push_back(ultraface::Detection{det.bbox, det.label_id, det.score});
    }
    return out;
}

}  // namespace

bool infer_ultraface_onnx(const std::string& onnx_path,
                          const cv::Mat& bgr_image,
                          float conf_th,
                          std::vector<UltraFaceResult>& results,
                          float iou_threshold,
                          int candidate_size,
                          int top_k,
                          const std::string& save_path,
                          cv::Mat* vis_out) {
    results.clear();
    if (bgr_image.empty()) {
        std::cerr << "[ultraface onnx] input image is empty\n";
        return false;
    }

    try {
        static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ultraface_onnx");
        static thread_local std::unique_ptr<Ort::Session> session;
        static thread_local std::string session_model_path;
        if (!session || session_model_path != onnx_path) {
            Ort::SessionOptions opts;
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            opts.SetIntraOpNumThreads(1);
            session = std::make_unique<Ort::Session>(env, onnx_path.c_str(), opts);
            session_model_path = onnx_path;
            std::cout << "[ultraface onnx] session loaded: " << session_model_path << std::endl;
        }

        int input_h = kDefaultInputH;
        int input_w = kDefaultInputW;
        bool use_nhwc = false;
        get_input_layout(*session, input_h, input_w, use_nhwc);

        const std::vector<cv::Vec4f> priors = ultraface::GeneratePriors(input_w, input_h);
        const std::vector<float> input_data =
            ultraface::PreprocessRknnF32(bgr_image, input_w, input_h, use_nhwc);

        std::array<int64_t, 4> input_dims = use_nhwc
            ? std::array<int64_t, 4>{1, input_h, input_w, 3}
            : std::array<int64_t, 4>{1, 3, input_h, input_w};

        Ort::AllocatorWithDefaultOptions allocator;
        auto input_name_ptr = session->GetInputNameAllocated(0, allocator);
        const char* input_name = input_name_ptr.get();

        std::vector<const char*> output_names;
        std::vector<Ort::AllocatedStringPtr> output_name_ptrs;
        const size_t output_count = session->GetOutputCount();
        output_names.reserve(output_count);
        output_name_ptrs.reserve(output_count);
        for (size_t i = 0; i < output_count; ++i) {
            output_name_ptrs.push_back(session->GetOutputNameAllocated(i, allocator));
            output_names.push_back(output_name_ptrs.back().get());
        }

        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            mem_info,
            const_cast<float*>(input_data.data()),
            input_data.size(),
            input_dims.data(),
            input_dims.size());

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<Ort::Value> outputs = session->Run(
            Ort::RunOptions{nullptr},
            &input_name,
            &input_tensor,
            1,
            output_names.data(),
            output_names.size());
        const auto t1 = std::chrono::steady_clock::now();
        const double infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::vector<float> scores;
        std::vector<float> raw_boxes;
        if (!extract_outputs(*session, outputs, priors.size(), scores, raw_boxes)) {
            std::cerr << "[ultraface onnx] failed to identify outputs\n";
            return false;
        }

        const std::vector<cv::Vec4f> decoded_boxes = ultraface::DecodeBoxes(raw_boxes, priors);
        const std::vector<ultraface::Detection> detections = ultraface::PredictDetections(
            scores,
            decoded_boxes,
            bgr_image.cols,
            bgr_image.rows,
            conf_th,
            iou_threshold,
            top_k,
            candidate_size);
        results = convert_results(detections);

        if (vis_out || !save_path.empty()) {
            const cv::Mat vis = ultraface::DrawDetections(
                bgr_image, detections, std::vector<std::string>{"background", "face"});
            if (vis_out) *vis_out = vis;
            if (!save_path.empty()) cv::imwrite(save_path, vis);
        }

        std::cout << "[ultraface onnx] faces=" << results.size()
                  << " time=" << infer_ms << " ms"
                  << " input=" << input_w << "x" << input_h
                  << " layout=" << (use_nhwc ? "nhwc" : "nchw")
                  << std::endl;
    } catch (const Ort::Exception& e) {
        std::cerr << "[ultraface onnx] runtime error: " << e.what() << std::endl;
        return false;
    } catch (const std::exception& e) {
        std::cerr << "[ultraface onnx] exception: " << e.what() << std::endl;
        return false;
    }

    return true;
}
