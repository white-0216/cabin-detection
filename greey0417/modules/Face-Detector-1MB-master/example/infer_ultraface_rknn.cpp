#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <rknn_api.h>

#include "ultraface_common.h"

namespace {

struct Args {
    std::string model_path{"models/Face-Detector-1MB-master/version-slim-320_simplified.rknn"};
    std::string image_path;
    std::string save_path{"ultraface_rknn_result.jpg"};
    std::string labels_path;
    std::string input_size{"320,240"};
    std::string input_format{"auto"};  // auto|nhwc|nchw
    std::string core_mask{"auto"};     // auto|0|1|2|0_1|0_1_2|all
    bool manual_normalize{false};
    float threshold{0.7f};
    float iou_threshold{0.3f};
    int candidate_size{200};
    int top_k{-1};
};

void PrintUsage(const char* prog) {
    std::cout
        << "Usage: " << prog << " --image <image> [options]\n"
        << "Options:\n"
        << "  --model <path>         RKNN model path\n"
        << "  --image <path>         input image path\n"
        << "  --save <path>          annotated output path\n"
        << "  --labels <path>        optional label file (default: background/face)\n"
        << "  --input-size <w,h>     model input size, default 320,240\n"
        << "  --input-format <fmt>   auto|nhwc|nchw\n"
        << "  --core-mask <mask>     auto|0|1|2|0_1|0_1_2|all\n"
        << "  --manual-normalize     use float32 ((img-127)/128) input instead of uint8\n"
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
        } else if (a == "--input-format" && i + 1 < argc) {
            args.input_format = ultraface::ToLower(argv[++i]);
        } else if (a == "--core-mask" && i + 1 < argc) {
            args.core_mask = ultraface::ToLower(argv[++i]);
        } else if (a == "--manual-normalize") {
            args.manual_normalize = true;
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

bool ReadFile(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamsize size = f.tellg();
    f.seekg(0, std::ios::beg);
    if (size <= 0) return false;
    out.resize(static_cast<size_t>(size));
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), size));
}

bool ParseCoreMask(const std::string& s, rknn_core_mask& mask) {
    if (s == "auto") {
        mask = RKNN_NPU_CORE_AUTO;
        return true;
    }
    if (s == "0") {
        mask = RKNN_NPU_CORE_0;
        return true;
    }
    if (s == "1") {
        mask = RKNN_NPU_CORE_1;
        return true;
    }
    if (s == "2") {
        mask = RKNN_NPU_CORE_2;
        return true;
    }
    if (s == "0_1") {
        mask = RKNN_NPU_CORE_0_1;
        return true;
    }
    if (s == "0_1_2") {
        mask = RKNN_NPU_CORE_0_1_2;
        return true;
    }
    if (s == "all") {
        mask = RKNN_NPU_CORE_ALL;
        return true;
    }
    return false;
}

std::vector<int64_t> AttrDimsToVector(const rknn_tensor_attr& attr) {
    std::vector<int64_t> dims;
    dims.reserve(attr.n_dims);
    for (uint32_t i = 0; i < attr.n_dims; ++i) {
        dims.push_back(static_cast<int64_t>(attr.dims[i]));
    }
    return dims;
}

bool ExtractOutputs(const std::vector<rknn_tensor_attr>& attrs,
                    const std::vector<rknn_output>& outputs,
                    size_t num_priors,
                    std::vector<float>& out_scores,
                    std::vector<float>& out_boxes) {
    out_scores.clear();
    out_boxes.clear();

    for (size_t i = 0; i < outputs.size(); ++i) {
        const std::string name = ultraface::ToLower(attrs[i].name ? attrs[i].name : "");
        const std::vector<int64_t> dims = AttrDimsToVector(attrs[i]);
        const float* data = reinterpret_cast<const float*>(outputs[i].buf);

        if (out_scores.empty() &&
            (name.find("score") != std::string::npos || name.find("conf") != std::string::npos) &&
            ultraface::NormalizeOutputLayout(dims, data, num_priors, ultraface::kNumClasses, out_scores)) {
            continue;
        }
        if (out_boxes.empty() &&
            (name.find("box") != std::string::npos || name.find("loc") != std::string::npos) &&
            ultraface::NormalizeOutputLayout(dims, data, num_priors, 4, out_boxes)) {
            continue;
        }
    }

    for (size_t i = 0; i < outputs.size(); ++i) {
        const std::vector<int64_t> dims = AttrDimsToVector(attrs[i]);
        const float* data = reinterpret_cast<const float*>(outputs[i].buf);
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

    std::vector<uint8_t> model_data;
    if (!ReadFile(args.model_path, model_data)) {
        std::cerr << "failed to read RKNN model: " << args.model_path << '\n';
        return 1;
    }

    cv::Mat image_bgr = cv::imread(args.image_path, cv::IMREAD_COLOR);
    if (image_bgr.empty()) {
        std::cerr << "failed to read image: " << args.image_path << '\n';
        return 1;
    }

    const std::vector<cv::Vec4f> priors = ultraface::GeneratePriors(input_w, input_h);
    const std::vector<std::string> class_names = ultraface::LoadClassNames(args.labels_path);

    rknn_context ctx = 0;
    int ret = rknn_init(&ctx, model_data.data(), static_cast<uint32_t>(model_data.size()), 0, nullptr);
    if (ret != RKNN_SUCC) {
        std::cerr << "rknn_init failed: " << ret << '\n';
        return 1;
    }

    rknn_core_mask core_mask = RKNN_NPU_CORE_AUTO;
    if (!ParseCoreMask(args.core_mask, core_mask)) {
        std::cerr << "invalid --core-mask: " << args.core_mask << '\n';
        rknn_destroy(ctx);
        return 1;
    }
    ret = rknn_set_core_mask(ctx, core_mask);
    if (ret != RKNN_SUCC) {
        std::cerr << "[warn] rknn_set_core_mask(" << args.core_mask << ") failed: " << ret << '\n';
    }

    rknn_input_output_num io_num;
    std::memset(&io_num, 0, sizeof(io_num));
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC || io_num.n_input < 1 || io_num.n_output < 2) {
        std::cerr << "rknn_query in/out num failed: " << ret << '\n';
        rknn_destroy(ctx);
        return 1;
    }

    rknn_tensor_attr input_attr;
    std::memset(&input_attr, 0, sizeof(input_attr));
    input_attr.index = 0;
    ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &input_attr, sizeof(input_attr));
    if (ret != RKNN_SUCC) {
        std::cerr << "rknn_query input attr failed: " << ret << '\n';
        rknn_destroy(ctx);
        return 1;
    }

    bool use_nhwc = true;
    if (args.input_format == "nhwc") {
        use_nhwc = true;
    } else if (args.input_format == "nchw") {
        use_nhwc = false;
    } else if (input_attr.fmt == RKNN_TENSOR_NCHW) {
        use_nhwc = false;
    }

    std::vector<uint8_t> input_u8;
    std::vector<float> input_f32;
    rknn_input input;
    std::memset(&input, 0, sizeof(input));
    input.index = 0;
    input.fmt = use_nhwc ? RKNN_TENSOR_NHWC : RKNN_TENSOR_NCHW;
    input.pass_through = 0;
    if (args.manual_normalize) {
        input_f32 = ultraface::PreprocessRknnF32(image_bgr, input_w, input_h, use_nhwc);
        input.type = RKNN_TENSOR_FLOAT32;
        input.size = static_cast<uint32_t>(input_f32.size() * sizeof(float));
        input.buf = input_f32.data();
    } else {
        input_u8 = ultraface::PreprocessRknnU8(image_bgr, input_w, input_h, use_nhwc);
        input.type = RKNN_TENSOR_UINT8;
        input.size = static_cast<uint32_t>(input_u8.size() * sizeof(uint8_t));
        input.buf = input_u8.data();
    }

    ret = rknn_inputs_set(ctx, 1, &input);
    if (ret != RKNN_SUCC) {
        std::cerr << "rknn_inputs_set failed: " << ret << '\n';
        rknn_destroy(ctx);
        return 1;
    }

    std::vector<rknn_tensor_attr> output_attrs(io_num.n_output);
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        std::memset(&output_attrs[i], 0, sizeof(rknn_tensor_attr));
        output_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &output_attrs[i], sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            std::cerr << "rknn_query output attr failed: " << ret << '\n';
            rknn_destroy(ctx);
            return 1;
        }
    }

    std::vector<rknn_output> outputs(io_num.n_output);
    for (auto& out : outputs) {
        std::memset(&out, 0, sizeof(out));
        out.want_float = 1;
    }

    const auto t0 = std::chrono::steady_clock::now();
    ret = rknn_run(ctx, nullptr);
    if (ret != RKNN_SUCC) {
        std::cerr << "rknn_run failed: " << ret << '\n';
        rknn_destroy(ctx);
        return 1;
    }
    ret = rknn_outputs_get(ctx, io_num.n_output, outputs.data(), nullptr);
    if (ret != RKNN_SUCC) {
        std::cerr << "rknn_outputs_get failed: " << ret << '\n';
        rknn_destroy(ctx);
        return 1;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<float> scores;
    std::vector<float> raw_boxes;
    if (!ExtractOutputs(output_attrs, outputs, priors.size(), scores, raw_boxes)) {
        std::cerr << "failed to identify UltraFace RKNN outputs\n";
        rknn_outputs_release(ctx, io_num.n_output, outputs.data());
        rknn_destroy(ctx);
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

    std::cout << "UltraFace RKNN: " << detections.size() << " face(s), " << infer_ms
              << " ms, layout=" << (use_nhwc ? "nhwc" : "nchw")
              << ", input_type=" << (args.manual_normalize ? "float32" : "uint8") << '\n';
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

    rknn_outputs_release(ctx, io_num.n_output, outputs.data());
    rknn_destroy(ctx);
    return 0;
}

/*
Build on the board from repo root:
g++ -std=c++17 -O2 \
  modules/Face-Detector-1MB-master/example/infer_ultraface_rknn.cpp \
  -Ithird_party/librknn_api/include \
  -Lthird_party/librknn_api/aarch64 -lrknnrt \
  $(pkg-config --cflags --libs opencv4) \
  -Wl,-rpath,$PWD/third_party/librknn_api/aarch64 \
  -o /tmp/infer_ultraface_rknn

Single-image board test:
export LD_LIBRARY_PATH=$PWD/third_party/librknn_api/aarch64:$LD_LIBRARY_PATH
/tmp/infer_ultraface_rknn \
  --model models/Face-Detector-1MB-master/version-slim-320_simplified.rknn \
  --image data/rgb/0205夜晚/ir_proc/000150.png \
  --save /tmp/ultraface_rknn_result.jpg \
  --core-mask auto
*/
