#include "infer_mobilenetv3_rknn.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

#include "rknn_api.h"

namespace {

constexpr int kDefaultInputW = 96;
constexpr int kDefaultInputH = 128;

bool load_labels(const std::string& path, std::vector<std::string>& labels) {
    std::ifstream f(path);
    if (!f.is_open()) {
        std::cerr << "[mobilenetv3 rknn] cannot open labels file: " << path << std::endl;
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
        std::cerr << "[mobilenetv3 rknn] cannot open model file: " << path << std::endl;
        return false;
    }
    std::streamsize size = f.tellg();
    f.seekg(0, std::ios::beg);
    data.resize(static_cast<size_t>(size));
    if (!f.read(reinterpret_cast<char*>(data.data()), size)) {
        std::cerr << "[mobilenetv3 rknn] failed to read model file: " << path << std::endl;
        return false;
    }
    return true;
}

struct MobilenetRknnCache {
    rknn_context ctx = 0;
    rknn_input_output_num io_num{};
    rknn_tensor_attr in_attr{};
    std::string model_path;
    bool logged = false;

    ~MobilenetRknnCache() { reset(); }

    void reset() {
        if (ctx != 0) {
            rknn_destroy(ctx);
            ctx = 0;
        }
        io_num = rknn_input_output_num{};
        std::memset(&in_attr, 0, sizeof(in_attr));
        model_path.clear();
        logged = false;
    }

    bool ensure(const std::string& path) {
        if (ctx != 0 && model_path == path) return true;
        reset();

        std::vector<uint8_t> model_data;
        if (!load_model(path, model_data)) {
            return false;
        }
        if (rknn_init(&ctx, model_data.data(),
                      static_cast<uint32_t>(model_data.size()),
                      0, nullptr) != RKNN_SUCC) {
            std::cerr << "[mobilenetv3 rknn] rknn_init failed" << std::endl;
            reset();
            return false;
        }
        if (rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)) != RKNN_SUCC || io_num.n_input < 1) {
            std::cerr << "[mobilenetv3 rknn] query in/out num failed" << std::endl;
            reset();
            return false;
        }
        std::memset(&in_attr, 0, sizeof(in_attr));
        in_attr.index = 0;
        if (rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr)) != RKNN_SUCC) {
            std::cerr << "[mobilenetv3 rknn] query input attr failed" << std::endl;
            reset();
            return false;
        }

        model_path = path;
        logged = false;
        std::cout << "[mobilenetv3 rknn] context loaded: " << model_path << std::endl;
        return true;
    }
};

}  // namespace

bool infer_mobilenetv3_rknn(const std::string& model_path,
                            const cv::Mat& bgr_image,
                            const std::vector<std::string>& labels,
                            const char* target,
                            MobilenetV3Result& result) {
    (void)target;  // target selection not used with current RKNN API
    if (bgr_image.empty()) {
        std::cerr << "[mobilenetv3 rknn] input image is empty" << std::endl;
        return false;
    }

    static thread_local MobilenetRknnCache cache;
    if (!cache.ensure(model_path)) {
        return false;
    }
    rknn_context ctx = cache.ctx;
    rknn_tensor_attr in_attr = cache.in_attr;

    if (!cache.logged) {
        std::cout << "[mobilenetv3 rknn] input type=" << in_attr.type
                  << " fmt=" << in_attr.fmt
                  << " qnt_type=" << in_attr.qnt_type
                  << " scale=" << in_attr.scale << " zp=" << in_attr.zp
                  << " n_dims=" << in_attr.n_dims << " dims=";
        for (int i = 0; i < static_cast<int>(in_attr.n_dims); ++i) {
            std::cout << in_attr.dims[i] << (i + 1 == static_cast<int>(in_attr.n_dims) ? "" : "x");
        }
        std::cout << " size=" << in_attr.size << std::endl;
        cache.logged = true;
    }

    int in_h = kDefaultInputH;
    int in_w = kDefaultInputW;
    rknn_tensor_format input_fmt = in_attr.fmt;
    if (input_fmt != RKNN_TENSOR_NCHW && input_fmt != RKNN_TENSOR_NHWC) {
        input_fmt = RKNN_TENSOR_NCHW;
    }
    if (in_attr.n_dims >= 4) {
        if (input_fmt == RKNN_TENSOR_NHWC) {
            int maybe_h = in_attr.dims[1];
            int maybe_w = in_attr.dims[2];
            if (maybe_h > 0 && maybe_w > 0) { in_h = maybe_h; in_w = maybe_w; }
        } else {  // NCHW
            int maybe_h = in_attr.dims[2];
            int maybe_w = in_attr.dims[3];
            if (maybe_h > 0 && maybe_w > 0) { in_h = maybe_h; in_w = maybe_w; }
        }
    } else if (in_attr.n_dims == 3) {
        if (input_fmt == RKNN_TENSOR_NHWC) {
            int maybe_h = in_attr.dims[0];
            int maybe_w = in_attr.dims[1];
            if (maybe_h > 0 && maybe_w > 0) { in_h = maybe_h; in_w = maybe_w; }
        } else {  // CHW
            int maybe_h = in_attr.dims[1];
            int maybe_w = in_attr.dims[2];
            if (maybe_h > 0 && maybe_w > 0) { in_h = maybe_h; in_w = maybe_w; }
        }
    }
    // RKNN normalize on some runtimes only accepts NHWC source layout.
    // For 1-channel input, NHWC and NCHW memory layout are equivalent.
    bool is_single_channel = false;
    if (in_attr.n_dims >= 4) {
        is_single_channel = (in_attr.dims[1] == 1 || in_attr.dims[3] == 1);
    }
    if (is_single_channel) {
        input_fmt = RKNN_TENSOR_NHWC;
    }

    cv::Mat gray;
    if (bgr_image.channels() == 1) {
        gray = bgr_image;
    } else {
        cv::cvtColor(bgr_image, gray, cv::COLOR_BGR2GRAY);
    }
    cv::Mat resized;
    cv::resize(gray, resized, cv::Size(in_w, in_h), 0, 0, cv::INTER_AREA);

    bool is_uint8 = (in_attr.type == RKNN_TENSOR_UINT8 || in_attr.type == RKNN_TENSOR_INT8);
    std::vector<uint8_t> input_u8;
    std::vector<float> input_f;
    if (is_uint8) {
        input_u8.assign(resized.data, resized.data + resized.total());
    } else {
        // Expect RKNN model to handle mean/std; feed raw 0-255 float values.
        resized.convertTo(resized, CV_32F);
        if (!resized.isContinuous()) resized = resized.clone();
        input_f.resize(resized.total());
        std::memcpy(input_f.data(), resized.data, input_f.size() * sizeof(float));
    }

    rknn_input in{};
    in.index = 0;
    in.fmt = input_fmt;
    if (is_uint8) {
        // Keep raw 0-255 u8 input for quantized models.
        in.type = RKNN_TENSOR_UINT8;
        in.size = static_cast<uint32_t>(input_u8.size() * sizeof(uint8_t));
        in.buf = input_u8.data();
    } else {
        in.type = RKNN_TENSOR_FLOAT32;
        in.size = input_f.size() * sizeof(float);
        in.buf = input_f.data();
    }
    if (rknn_inputs_set(ctx, 1, &in) != RKNN_SUCC) {
        std::cerr << "[mobilenetv3 rknn] rknn_inputs_set failed" << std::endl;
        cache.reset();
        return false;
    }

    if (rknn_run(ctx, nullptr) != RKNN_SUCC) {
        std::cerr << "[mobilenetv3 rknn] rknn_run failed" << std::endl;
        cache.reset();
        return false;
    }

    rknn_output out{};
    out.want_float = 1;
    if (rknn_outputs_get(ctx, 1, &out, nullptr) != RKNN_SUCC) {
        std::cerr << "[mobilenetv3 rknn] rknn_outputs_get failed" << std::endl;
        cache.reset();
        return false;
    }

    float* logits = static_cast<float*>(out.buf);
    int num_classes = out.size / static_cast<int>(sizeof(float));
    if (num_classes <= 0) {
        std::cerr << "[mobilenetv3 rknn] invalid output size" << std::endl;
        rknn_outputs_release(ctx, 1, &out);
        cache.reset();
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
    if (sum > 0.f) {
        for (auto& p : prob) p /= sum;
    }

    auto max_it = std::max_element(prob.begin(), prob.end());
    int idx = static_cast<int>(max_it - prob.begin());

    std::string label = std::to_string(idx);
    if (!labels.empty() && idx < static_cast<int>(labels.size())) {
        label = labels[idx];
    }

    result.index = idx;
    result.label = label;
    result.probability = prob[idx];

    rknn_outputs_release(ctx, 1, &out);
    return true;
}

bool infer_mobilenetv3_rknn_from_path(const std::string& model_path,
                                      const std::string& image_path,
                                      const std::string& labels_path,
                                      const char* target,
                                      MobilenetV3Result& result) {
    cv::Mat bgr = cv::imread(image_path);
    if (bgr.empty()) {
        std::cerr << "[mobilenetv3 rknn] failed to read image: " << image_path << std::endl;
        return false;
    }

    std::vector<std::string> labels;
    if (!labels_path.empty()) {
        if (!load_labels(labels_path, labels)) {
            return false;
        }
    }

    return infer_mobilenetv3_rknn(model_path, bgr, labels, target, result);
}
