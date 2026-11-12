#include <iostream>
#include <string>

#include "../include/infer_belt_onnx.h"

namespace {
struct Args {
    std::string onnx_path{"belt_cls.onnx"};
    std::string image_path;
    std::string labels_path{"label.name"};
    std::string save_path{"result_belt.jpg"};
    bool use_int8{false};
};

void print_usage() {
    std::cout << "Usage: infer_belt_onnx --image path [--onnx belt_cls.onnx] "
                 "[--labels label.name] [--save result.jpg] [--int8]\n";
}

bool parse_args(int argc, char** argv, Args& args) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--onnx" && i + 1 < argc) {
            args.onnx_path = argv[++i];
        } else if (a == "--image" && i + 1 < argc) {
            args.image_path = argv[++i];
        } else if (a == "--labels" && i + 1 < argc) {
            args.labels_path = argv[++i];
        } else if (a == "--save" && i + 1 < argc) {
            args.save_path = argv[++i];
        } else if (a == "--int8") {
            args.use_int8 = true;
        } else {
            std::cerr << "Unknown or incomplete arg: " << a << "\n";
            return false;
        }
    }
    if (args.image_path.empty()) {
        std::cerr << "--image is required\n";
        return false;
    }
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    Args args;
    if (!parse_args(argc, argv, args)) {
        print_usage();
        return 1;
    }

    BeltOnnxResult result;
    if (!infer_belt_onnx_from_path(args.onnx_path, args.image_path,
                                   args.labels_path, args.use_int8,
                                   args.save_path, result)) {
        std::cerr << "inference failed\n";
        return 1;
    }

    std::cout << "pred: " << result.index << " (" << result.label
              << "), prob=" << result.probability << std::endl;
    if (!args.save_path.empty()) {
        std::cout << "saved " << args.save_path << std::endl;
    }
    return 0;
}

/*
Build example (run from repo root):
g++ modules/Shufflenet_belt/example/infer_belt_onnx.cpp \
  modules/Shufflenet_belt/src/infer_belt_onnx.cpp -std=c++17 -O2 \
  -Ithird_party/onnxruntime-linux-x64-1.18.1/include \
  -Imodules/Shufflenet_belt/include \
  -Lthird_party/onnxruntime-linux-x64-1.18.1/lib -lonnxruntime \
  $(pkg-config --cflags --libs opencv4) \
  -Wl,-rpath,/home/xdu/智能座舱项目/DMS_OMS/third_party/onnxruntime-linux-x64-1.18.1/lib
*/
