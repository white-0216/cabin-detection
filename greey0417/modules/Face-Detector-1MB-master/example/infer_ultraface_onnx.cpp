#include <array>
#include <chrono>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

#include "ultraface_common.h"

namespace {

struct Args {
    std::string model_path{"models/Face-Detector-1MB-master/version-slim-320_simplified.onnx"};
    std::string image_path;
    std::string save_path{"ultraface_onnx_result.jpg"};
    std::string labels_path;
    std::string input_size{"320,240"};
    float threshold{0.7f};
    float iou_threshold{0.3f};
    int candidate_size{200};
    int top_k{-1};
};

void PrintUsage(const char* prog) {
    std::cout
        << "Usage: " << prog << " --image <image> [options]\n"
        << "Options:\n"
        << "  --model <path>         ONNX model path\n"
        << "  --image <path>         input image path\n"
        << "  --save <path>          annotated output path\n"
        << "  --labels <path>        optional label file (default: background/face)\n"
        << "  --input-size <w,h>     model input size, default 320,240\n"
        << "  --threshold <float>    confidence threshold, default 0.7\n"
        << "  --iou-threshold <f>    NMS IoU threshold, default 0.3\n"
        << "  --candidate-size <N>   keep top-N before NMS, default 200\n"
        << "  --top-k <N>            keep top-k after NMS per class, default -1\n";
}

bool ParseArgs(int argc, char** argv, Args& args) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            args.model_path = argv[++i];
        } else if (a == "--image" && i + 1 < argc) {
            args.image_path = argv[++i];
        } else if (a == "--save" && i + 1 < argc) {
            args.save_path = argv[++i];
        } else if (a == "--labels" && i + 1 < argc) {
            args.labels_path = argv[++i];
        } else if (a == "--input-size" && i + 1 < argc) {
            args.input_size = argv[++i];
        } else if (a == "--threshold" && i + 1 < argc) {
            args.threshold = std::stof(argv[++i]);
        } else if (a == "--iou-threshold" && i + 1 < argc) {
            args.iou_threshold = std::stof(argv[++i]);
        } else if (a == "--candidate-size" && i + 1 < argc) {
            args.candidate_size = std::stoi(argv[++i]);
        } else if (a == "--top-k" && i + 1 < argc) {
            args.top_k = std::stoi(argv[++i]);
        } else if (a == "-h" || a == "--help") {
            PrintUsage(argv[0]);
            return false;
        } else {
            std::cerr << "Unknown or incomplete arg: " << a << '\n';
            return false;
        }
    }
    if (args.image_path.empty()) {
        std::cerr << "--image is required\n";
        return false;
    }
    return true;
}

bool TryAssignOutput(const std::string& name,
                     const std::vector<int64_t>& dims,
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

bool ExtractOutputs(Ort::Session& session,
                    const std::vector<Ort::Value>& outputs,
                    size_t num_priors,
                    std::vector<float>& out_scores,
                    std::vector<float>& out_boxes) {
    out_scores.clear();
    out_boxes.clear();

    for (size_t i = 0; i < outputs.size(); ++i) {
        const auto info = outputs[i].GetTensorTypeAndShapeInfo();
        const std::vector<int64_t> dims = info.GetShape();
        const float* data = outputs[i].GetTensorData<float>();

        Ort::AllocatorWithDefaultOptions allocator;
        const std::string name = ultraface::ToLower(session.GetOutputNameAllocated(i, allocator).get());

        if (out_scores.empty() &&
            (name.find("score") != std::string::npos || name.find("conf") != std::string::npos) &&
            TryAssignOutput(name, dims, data, num_priors, ultraface::kNumClasses, out_scores)) {
            continue;
        }
        if (out_boxes.empty() &&
            (name.find("box") != std::string::npos || name.find("loc") != std::string::npos) &&
            TryAssignOutput(name, dims, data, num_priors, 4, out_boxes)) {
            continue;
        }
    }

    for (const auto& output : outputs) {
        const auto info = output.GetTensorTypeAndShapeInfo();
        const std::vector<int64_t> dims = info.GetShape();
        const float* data = output.GetTensorData<float>();
        if (out_scores.empty() &&
            ultraface::NormalizeOutputLayout(dims, data, num_priors, ultraface::kNumClasses, out_scores)) {
            continue;
        }
        if (out_boxes.empty() &&
            ultraface::NormalizeOutputLayout(dims, data, num_priors, 4, out_boxes)) {
            continue;
        }
    }

    return !out_scores.empty() && !out_boxes.empty();
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    if (!ParseArgs(argc, argv, args)) {
        return args.image_path.empty() ? 1 : 0;
    }

    int input_w = 0;
    int input_h = 0;
    if (!ultraface::ParseInputSize(args.input_size, input_w, input_h)) {
        std::cerr << "invalid --input-size: " << args.input_size << '\n';
        return 1;
    }

    cv::Mat image_bgr = cv::imread(args.image_path, cv::IMREAD_COLOR);
    if (image_bgr.empty()) {
        std::cerr << "failed to read image: " << args.image_path << '\n';
        return 1;
    }

    const std::vector<cv::Vec4f> priors = ultraface::GeneratePriors(input_w, input_h);
    const std::vector<std::string> class_names = ultraface::LoadClassNames(args.labels_path);

    Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "ultraface_onnx");
    Ort::SessionOptions opts;
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.SetIntraOpNumThreads(1);

    Ort::Session session(env, args.model_path.c_str(), opts);
    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name_ptr = session.GetInputNameAllocated(0, allocator);
    const char* input_name = input_name_ptr.get();

    cv::Mat blob = ultraface::PreprocessOnnx(image_bgr, input_w, input_h);
    std::array<int64_t, 4> input_dims{1, 3, input_h, input_w};
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        blob.ptr<float>(),
        static_cast<size_t>(blob.total()),
        input_dims.data(),
        input_dims.size());

    std::vector<const char*> output_names;
    const size_t output_count = session.GetOutputCount();
    output_names.reserve(output_count);
    std::vector<Ort::AllocatedStringPtr> output_name_ptrs;
    output_name_ptrs.reserve(output_count);
    for (size_t i = 0; i < output_count; ++i) {
        output_name_ptrs.push_back(session.GetOutputNameAllocated(i, allocator));
        output_names.push_back(output_name_ptrs.back().get());
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Ort::Value> outputs = session.Run(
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
    if (!ExtractOutputs(session, outputs, priors.size(), scores, raw_boxes)) {
        std::cerr << "failed to identify UltraFace ONNX outputs\n";
        return 1;
    }

    const std::vector<cv::Vec4f> decoded_boxes = ultraface::DecodeBoxes(raw_boxes, priors);
    const std::vector<ultraface::Detection> detections = ultraface::PredictDetections(
        scores, decoded_boxes,
        image_bgr.cols, image_bgr.rows,
        args.threshold, args.iou_threshold, args.top_k, args.candidate_size);

    cv::Mat annotated = ultraface::DrawDetections(image_bgr, detections, class_names);
    if (!args.save_path.empty()) {
        cv::imwrite(args.save_path, annotated);
    }

    std::cout << "UltraFace ONNX: " << detections.size() << " face(s), " << infer_ms << " ms\n";
    for (size_t i = 0; i < detections.size(); ++i) {
        const auto& det = detections[i];
        std::cout << "#" << i
                  << " bbox=(" << det.box.x << "," << det.box.y << ","
                  << det.box.width << "," << det.box.height << ")"
                  << " score=" << det.score << '\n';
    }
    if (!args.save_path.empty()) {
        std::cout << "saved: " << args.save_path << '\n';
    }
    return 0;
}

/*
Build from repo root:
g++ -std=c++17 -O2 \
  modules/Face-Detector-1MB-master/example/infer_ultraface_onnx.cpp \
  -Ithird_party/onnxruntime-linux-x64-1.18.1/include \
  -Lthird_party/onnxruntime-linux-x64-1.18.1/lib -lonnxruntime \
  $(pkg-config --cflags --libs opencv4) \
  -Wl,-rpath,$PWD/third_party/onnxruntime-linux-x64-1.18.1/lib \
  -o /tmp/infer_ultraface_onnx

Single-image test:
/tmp/infer_ultraface_onnx \
  --model models/Face-Detector-1MB-master/version-slim-320_simplified.onnx \
  --image data/rgb/0205夜晚/ir_proc/000150.png \
  --save /tmp/ultraface_onnx_result.jpg
*/
