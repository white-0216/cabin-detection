#include "infer_belt_rknn.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>

#include "rknn_api.h"

namespace {

constexpr int kInputWidth = 320;
constexpr int kInputHeight = 240;

bool load_labels(const std::string& path, std::vector<std::string>& labels) {
    std::ifstream f(path);
    if (!f.is_open()) {
        std::cerr << "cannot open labels file: " << path << std::endl;
        return false;
    }
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
            line.pop_back();
        }
        labels.push_back(line);
    }
    return true;
}

bool load_model(const std::string& path, std::vector<uint8_t>& data) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        std::cerr << "cannot open model file: " << path << std::endl;
        return false;
    }
    std::streamsize size = f.tellg();
    f.seekg(0, std::ios::beg);
    data.resize(static_cast<size_t>(size));
    if (!f.read(reinterpret_cast<char*>(data.data()), size)) {
        std::cerr << "failed to read model file: " << path << std::endl;
        return false;
    }
    return true;
}

}  // namespace

bool infer_belt_rknn(const std::string& model_path,
                     const cv::Mat& bgr_image,
                     const std::vector<std::string>& labels,
                     const char* target,
                     BeltResult& result) {
    (void)target;  // target selection not used with current RKNN API
    if (bgr_image.empty()) {
        std::cerr << "input image is empty" << std::endl;
        return false;
    }

    // Load model into memory for rknn_init
    std::vector<uint8_t> model_data;
    if (!load_model(model_path, model_data)) {
        return false;
    }

    rknn_context ctx = 0;
    if (rknn_init(&ctx, model_data.data(),
                  static_cast<uint32_t>(model_data.size()),
                  0, nullptr) != RKNN_SUCC) {
        std::cerr << "rknn_init failed" << std::endl;
        return false;
    }

    // Query model input attr to match expected layout
    rknn_input_output_num io_num{};
    if (rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)) != RKNN_SUCC || io_num.n_input < 1) {
        std::cerr << "query in/out num failed" << std::endl;
        rknn_destroy(ctx);
        return false;
    }
    rknn_tensor_attr in_attr{};
    in_attr.index = 0;
    if (rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr)) != RKNN_SUCC) {
        std::cerr << "query input attr failed" << std::endl;
        rknn_destroy(ctx);
        return false;
    }
    int in_h = kInputHeight;
    int in_w = kInputWidth;
    if (in_attr.n_dims >= 4) {
        // Try to derive H/W safely (some models store dims reversed).
        int maybe_h = in_attr.dims[in_attr.n_dims - 2];
        int maybe_w = in_attr.dims[in_attr.n_dims - 1];
        if (maybe_h > 0 && maybe_w > 0) { in_h = maybe_h; in_w = maybe_w; }
    }

    // Preprocess according to layout / type
    bool is_uint8 = (in_attr.type == RKNN_TENSOR_UINT8 || in_attr.type == RKNN_TENSOR_INT8);
    std::vector<uint8_t> input_u8;
    std::vector<float> input_f;
    if (in_attr.fmt == RKNN_TENSOR_NHWC) {
        cv::Mat resized;
        cv::resize(bgr_image, resized, cv::Size(in_w, in_h), 0, 0, cv::INTER_AREA);
        cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB); // NHWC RGB
        if (is_uint8) {
            input_u8.assign(resized.data, resized.data + resized.total() * resized.channels());
        } else {
            resized.convertTo(resized, CV_32F, 1.f / 255.f);
            input_f.resize(resized.total() * resized.channels());
            std::memcpy(input_f.data(), resized.ptr<float>(), input_f.size() * sizeof(float));
        }
    } else { // NCHW
        cv::Mat resized;
        cv::resize(bgr_image, resized, cv::Size(in_w, in_h), 0, 0, cv::INTER_AREA);
        cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB);
        std::vector<cv::Mat> ch(3);
        cv::split(resized, ch);
        size_t plane = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
        if (is_uint8) {
            input_u8.resize(3 * plane);
            std::memcpy(input_u8.data() + 0 * plane, ch[0].data, plane);
            std::memcpy(input_u8.data() + 1 * plane, ch[1].data, plane);
            std::memcpy(input_u8.data() + 2 * plane, ch[2].data, plane);
        } else {
            input_f.resize(3 * plane);
            cv::Mat chf;
            ch[0].convertTo(chf, CV_32F, 1.f/255.f); std::memcpy(input_f.data() + 0 * plane, chf.ptr<float>(), plane * sizeof(float));
            ch[1].convertTo(chf, CV_32F, 1.f/255.f); std::memcpy(input_f.data() + 1 * plane, chf.ptr<float>(), plane * sizeof(float));
            ch[2].convertTo(chf, CV_32F, 1.f/255.f); std::memcpy(input_f.data() + 2 * plane, chf.ptr<float>(), plane * sizeof(float));
        }
    }

    rknn_input in{};
    in.index = 0;
    in.type = in_attr.type;
    in.fmt = in_attr.fmt;
    if (is_uint8) {
        in.size = input_u8.size();
        in.buf = input_u8.data();
    } else {
        in.size = input_f.size() * sizeof(float);
        in.buf = input_f.data();
    }
    if (rknn_inputs_set(ctx, 1, &in) != RKNN_SUCC) {
        std::cerr << "rknn_inputs_set failed" << std::endl;
        rknn_destroy(ctx);
        return false;
    }

    if (rknn_run(ctx, nullptr) != RKNN_SUCC) {
        std::cerr << "rknn_run failed" << std::endl;
        rknn_destroy(ctx);
        return false;
    }

    rknn_output out{};
    out.want_float = 1;
    bool outputs_ready = false;
    if (rknn_outputs_get(ctx, 1, &out, nullptr) != RKNN_SUCC) {
        std::cerr << "rknn_outputs_get failed" << std::endl;
        rknn_destroy(ctx);
        return false;
    }
    outputs_ready = true;

    float* logits = static_cast<float*>(out.buf);
    int num_classes = out.size / static_cast<int>(sizeof(float));
    if (num_classes <= 0) {
        std::cerr << "invalid output size" << std::endl;
        rknn_outputs_release(ctx, 1, &out);
        rknn_destroy(ctx);
        return false;
    }

    std::vector<float> prob(num_classes);
    float maxlog = logits[0];
    for (int i = 1; i < num_classes; ++i) {
        maxlog = std::max(maxlog, logits[i]);
    }
    float sum = 0.f;
    for (int i = 0; i < num_classes; ++i) {
        prob[i] = std::exp(logits[i] - maxlog);
        sum += prob[i];
    }
    if (sum <= 0.f) {
        std::cerr << "softmax sum invalid" << std::endl;
        rknn_outputs_release(ctx, 1, &out);
        rknn_destroy(ctx);
        return false;
    }
    for (auto& p : prob) p /= sum;

    auto max_it = std::max_element(prob.begin(), prob.end());
    int idx = static_cast<int>(max_it - prob.begin());

    std::string label = std::to_string(idx);
    if (!labels.empty() && idx < static_cast<int>(labels.size())) {
        label = labels[idx];
    }

    result.index = idx;
    result.label = label;
    result.probability = prob[idx];

    if (outputs_ready) {
        rknn_outputs_release(ctx, 1, &out);
    }
    rknn_destroy(ctx);
    return true;
}

bool infer_belt_rknn_from_path(const std::string& model_path,
                               const std::string& image_path,
                               const std::string& labels_path,
                               const char* target,
                               BeltResult& result) {
    cv::Mat bgr = cv::imread(image_path);
    if (bgr.empty()) {
        std::cerr << "failed to read image: " << image_path << std::endl;
        return false;
    }

    std::vector<std::string> labels;
    if (!labels_path.empty()) {
        if (!load_labels(labels_path, labels)) {
            return false;
        }
    }

    return infer_belt_rknn(model_path, bgr, labels, target, result);
}
