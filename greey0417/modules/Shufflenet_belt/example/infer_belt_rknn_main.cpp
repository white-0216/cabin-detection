#include <iostream>
#include <string>

#include "../include/infer_belt_rknn.h"

int main(int argc, char** argv) {
    std::string model_path  = (argc > 1) ? argv[1] : "belt_cls.rknn";
    std::string image_path  = (argc > 2) ? argv[2] : "test.jpg";
    std::string labels_path = (argc > 3) ? argv[3] : "";
    std::string target_arg  = (argc > 4) ? argv[4] : "rk3576";
    const char* target =
        (target_arg == "none" || target_arg == "null" || target_arg == "host") ? nullptr
                                                                               : target_arg.c_str();  // nullptr runs on simulator/host

    BeltResult result;
    if (!infer_belt_rknn_from_path(model_path, image_path, labels_path, target, result)) {
        std::cerr << "inference failed" << std::endl;
        return 1;
    }

    std::cout << "pred: " << result.index << " (" << result.label
              << "), prob=" << result.probability << std::endl;
    return 0;
}

// Example build:
// g++ infer_belt_rknn_main.cpp ../src/infer_belt_rknn.cpp -I../include \
//   -I$RKNN_TOOLKIT2/include -L$RKNN_TOOLKIT2/lib -lrknn_api \
//   $(pkg-config --cflags --libs opencv4)
