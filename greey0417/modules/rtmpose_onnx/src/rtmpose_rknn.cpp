// infer_rtmpose_rknn.cc
#include <iostream>
#include <vector>
#include <fstream>
#include <opencv2/opencv.hpp>
#include <algorithm>
#include "rknn_api.h"

#include "rtmpose_rknn_common.h"

int main(int argc, char** argv) {
    const char* model_path = argc > 1 ? argv[1] : "rtmpose-ort/rtmpose-rknn/end2end.rknn";
    const char* image_path = argc > 2 ? argv[2] : "demo/resources/human-pose.jpg";

    cv::Mat img_bgr = cv::imread(image_path);
    if (img_bgr.empty()) { std::cerr << "read image failed\n"; return -1; }

    std::vector<uint16_t> input;
    cv::Mat trans;
    cv::Rect full(0, 0, img_bgr.cols, img_bgr.rows);
    if (!rtm_rknn::preprocess_bbox(img_bgr, full, input, trans)) {
        std::cerr << "preprocess failed\n"; return -1;
    }

    // load model file
    std::vector<uint8_t> model_buf;
    {
        std::ifstream f(model_path, std::ios::binary);
        if (!f) { std::cerr << "read model failed\n"; return -1; }
        f.seekg(0, std::ios::end);
        size_t sz = f.tellg(); f.seekg(0, std::ios::beg);
        model_buf.resize(sz);
        f.read(reinterpret_cast<char*>(model_buf.data()), sz);
    }

    rknn_context ctx = 0;
    if (rknn_init(&ctx, model_buf.data(), static_cast<uint32_t>(model_buf.size()), 0, nullptr) != RKNN_SUCC) {
        std::cerr << "rknn_init failed\n"; return -1;
    }
    // 设置输入属性
    rknn_input in;
    memset(&in, 0, sizeof(in));
    in.index = 0;
    in.type = RKNN_TENSOR_FLOAT16;
    in.size = input.size() * sizeof(uint16_t);
    in.fmt = RKNN_TENSOR_NHWC;
    in.buf = input.data();
    if (rknn_inputs_set(ctx, 1, &in) != RKNN_SUCC) {
        std::cerr << "inputs_set failed\n"; return -1;
    }

    if (rknn_run(ctx, nullptr) != RKNN_SUCC) {
        std::cerr << "rknn_run failed\n"; return -1;
    }

    // 查询输出数量
    rknn_input_output_num io_num{};
    rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    uint32_t n_out = io_num.n_output;
    std::vector<rknn_output> outputs(n_out);
    for (uint32_t i = 0; i < n_out; ++i) {
        outputs[i].want_float = 1;
        outputs[i].is_prealloc = 0;
    }
    if (rknn_outputs_get(ctx, n_out, outputs.data(), nullptr) != RKNN_SUCC) {
        std::cerr << "outputs_get failed\n"; return -1;
    }

    const int len_x = static_cast<int>(rtm_rknn::INPUT_W * rtm_rknn::SIMCC_SPLIT);
    const int len_y = static_cast<int>(rtm_rknn::INPUT_H * rtm_rknn::SIMCC_SPLIT);
    std::vector<cv::Point2f> coords;
    std::vector<float> scores;

    auto reorder_K_len = [](const float* src, const rknn_tensor_attr& attr, int K, int len,
                            std::vector<float>& dst) {
        dst.resize(static_cast<size_t>(K) * len);
        if (attr.n_dims >= 2) {
            int last = attr.dims[attr.n_dims - 1];
            int second = attr.dims[attr.n_dims - 2];
            if (last == len) { // [B, K, len]
                std::memcpy(dst.data(), src, dst.size() * sizeof(float));
                return;
            }
            if (last == K && second == len) { // [B, len, K]
                for (int k = 0; k < K; ++k) {
                    for (int i = 0; i < len; ++i) {
                        dst[k * len + i] = src[i * K + k];
                    }
                }
                return;
            }
        }
        std::memcpy(dst.data(), src, std::min<size_t>(dst.size(), attr.n_elems) * sizeof(float));
    };

    if (io_num.n_output >= 2) {
        rknn_tensor_attr attr_x{}, attr_y{};
        attr_x.index = 0; attr_y.index = 1;
        rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &attr_x, sizeof(attr_x));
        rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &attr_y, sizeof(attr_y));
        int Kx = (len_x > 0) ? static_cast<int>(attr_x.n_elems / len_x) : 0;
        int Ky = (len_y > 0) ? static_cast<int>(attr_y.n_elems / len_y) : 0;
        std::cout << "[demo] attr_x.n_elems=" << attr_x.n_elems
                  << " attr_y.n_elems=" << attr_y.n_elems
                  << " len_x=" << len_x << " len_y=" << len_y
                  << " Kx=" << Kx << " Ky=" << Ky << std::endl;
        if (attr_x.n_dims > 0 && attr_y.n_dims > 0) {
            std::cout << "[demo] attr_x dims=";
            for (int i = 0; i < attr_x.n_dims; ++i) std::cout << attr_x.dims[i] << (i+1==attr_x.n_dims?"" :"x");
            std::cout << " attr_y dims=";
            for (int i = 0; i < attr_y.n_dims; ++i) std::cout << attr_y.dims[i] << (i+1==attr_y.n_dims?"" :"x");
            std::cout << std::endl;
        }
        int K = std::min(Kx, Ky);
        if (K > 0) {
            std::vector<float> buf_x(attr_x.n_elems);
            std::vector<float> buf_y(attr_y.n_elems);
            std::memcpy(buf_x.data(), outputs[0].buf, buf_x.size() * sizeof(float));
            std::memcpy(buf_y.data(), outputs[1].buf, buf_y.size() * sizeof(float));
            std::vector<float> kx, ky;
            reorder_K_len(buf_x.data(), attr_x, K, len_x, kx);
            reorder_K_len(buf_y.data(), attr_y, K, len_y, ky);
            rtm_rknn::simcc_decode_two(kx.data(), ky.data(), K, len_x, len_y, coords, scores);
        }
    } else {
        rknn_tensor_attr attr{};
        attr.index = 0;
        rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr));
        int per_k = len_x + len_y;
        int K = (per_k > 0) ? static_cast<int>(attr.n_elems / per_k) : 0;
        std::cout << "[demo] single output attr.n_elems=" << attr.n_elems
                  << " len_x=" << len_x << " len_y=" << len_y
                  << " per_k=" << per_k << " K=" << K << std::endl;
        if (K > 0) {
            std::vector<float> buf(attr.n_elems);
            std::memcpy(buf.data(), outputs[0].buf, buf.size() * sizeof(float));
            rtm_rknn::simcc_decode_concat(buf.data(), K, len_x, len_y, coords, scores);
        }
    }

    // 反变换回原图
    cv::Mat inv_trans; cv::invertAffineTransform(trans, inv_trans);
    rtm_rknn::project_keypoints(coords, scores, inv_trans, 0.0f);
    for (size_t k = 0; k < coords.size(); ++k) {
        std::cout << "joint " << k << ": (" << coords[k].x << ", " << coords[k].y
                  << ") score=" << scores[k] << "\n";
    }

    rknn_outputs_release(ctx, n_out, outputs.data());
    rknn_destroy(ctx);
    return 0;
}
