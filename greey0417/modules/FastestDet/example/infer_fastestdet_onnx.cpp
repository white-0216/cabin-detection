#include <iostream>
#include <string>
#include <vector>
#include <fstream>

#include "../include/infer_fastestdet_rknn.h"

namespace {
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

struct Args {
    std::string rknn_path{"cocoFastestDet_plus.rknn"};
    std::string image_path{"3.jpg"};
    std::string labels_path{"category.names"};
    std::string save_path{"result_fastestdet_rknn.jpg"};
    float conf_th{0.65f};
};

void print_usage() {
    std::cout << "Usage: infer_fastestdet_rknn --image img.jpg [--rknn cocoFastestDet_plus.rknn] "
                 "[--labels category.names] [--save out.jpg] [--conf 0.65]\n";
}

bool parse_args(int argc, char** argv, Args& args) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--rknn" && i + 1 < argc) {
            args.rknn_path = argv[++i];
        } else if (a == "--image" && i + 1 < argc) {
            args.image_path = argv[++i];
        } else if (a == "--labels" && i + 1 < argc) {
            args.labels_path = argv[++i];
        } else if (a == "--save" && i + 1 < argc) {
            args.save_path = argv[++i];
        } else if (a == "--conf" && i + 1 < argc) {
            args.conf_th = std::stof(argv[++i]);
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

    std::vector<FastestDet> dets;
    cv::Mat img = cv::imread(args.image_path);
    auto labels = load_labels(args.labels_path);
    if (!infer_fastestdet_rknn(args.rknn_path, img, labels,
                               args.conf_th, dets, args.save_path, nullptr)) {
        std::cerr << "inference failed\n";
        return 1;
    }

    std::cout << "detections: " << dets.size() << std::endl;
    for (const auto& d : dets) {
        std::cout << d.cls << " " << d.score << " [" << d.x1 << "," << d.y1
                  << "," << d.x2 << "," << d.y2 << "]\n";
    }
    if (!args.save_path.empty()) {
        std::cout << "saved " << args.save_path << std::endl;
    }
    return 0;
}

/*
Build example (run from repo root, replace paths as needed):
g++ modules/FastestDet/example/infer_fastestdet_onnx.cpp \
   modules/FastestDet/src/infer_fastestdet_rknn.cpp -std=c++17 -O2 \
   -Imodules/FastestDet/include -Ithird_party/librknn_api/include \
   -Lthird_party/librknn_api/${RKNN_ARCH} -lrknnrt \
   $(pkg-config --cflags --libs opencv4)
*/
