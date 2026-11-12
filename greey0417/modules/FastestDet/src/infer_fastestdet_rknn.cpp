#include "infer_fastestdet_rknn.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>

#include "rknn_api.h"

namespace {
/*

若你想让工程版行为与示例完全一致，可做的同步点：

预处理：去掉减 128 的 int8 分支，始终用 NCHW 0–255 uint8（示例做法）。
输出解析：像示例一样根据输出 dims 判断通道位置，以防 NHWC 输出解析错误。
去掉多余功能/参数，使结果可完全对齐示例。
*/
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

std::vector<uint8_t> preprocess_nhwc_uint8(const cv::Mat& bgr, int in_w, int in_h) {
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(in_w, in_h), 0, 0, cv::INTER_AREA);
    std::vector<uint8_t> out(resized.total() * resized.channels());
    std::memcpy(out.data(), resized.data, out.size() * sizeof(uint8_t));
    return out;
}

std::vector<uint8_t> preprocess_nchw_uint8(const cv::Mat& bgr, int in_w, int in_h) {
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(in_w, in_h), 0, 0, cv::INTER_AREA);
    std::vector<cv::Mat> ch(3);
    cv::split(resized, ch); // B,G,R
    cv::Mat chw;
    cv::vconcat(ch, chw);   // [3H, W]
    std::vector<uint8_t> out(chw.total());
    std::memcpy(out.data(), chw.data, chw.total());
    return out;
}

std::vector<float> preprocess_nhwc_float(const cv::Mat& bgr, int in_w, int in_h) {
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(in_w, in_h), 0, 0, cv::INTER_AREA);
    cv::Mat f32;
    resized.convertTo(f32, CV_32F, 1.f / 255.f);
    std::vector<float> out(f32.total() * f32.channels());
    std::memcpy(out.data(), f32.ptr<float>(), out.size() * sizeof(float));
    return out;
}

std::vector<float> preprocess_nchw_float(const cv::Mat& bgr, int in_w, int in_h) {
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(in_w, in_h), 0, 0, cv::INTER_AREA);
    std::vector<cv::Mat> ch(3);
    cv::split(resized, ch); // B,G,R
    const size_t plane = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
    std::vector<float> out(3 * plane);
    for (int c = 0; c < 3; ++c) {
        cv::Mat f32;
        ch[c].convertTo(f32, CV_32F, 1.f / 255.f);
        std::memcpy(out.data() + c * plane, f32.ptr<float>(), plane * sizeof(float));
    }
    return out;
}

enum class FastestDetInputMode {
    Uint8Raw,
    FloatNorm,
};

const char* input_mode_name(FastestDetInputMode mode) {
    switch (mode) {
    case FastestDetInputMode::Uint8Raw:
        return "uint8_raw";
    case FastestDetInputMode::FloatNorm:
        return "float_norm";
    }
    return "unknown";
}

struct DecodedOutputLayout {
    int fh{0};
    int fw{0};
    int num_classes{0};
    bool is_nchw{true};
};

bool infer_output_layout(const rknn_tensor_attr& out_attr,
                         int label_count_hint,
                         DecodedOutputLayout& layout) {
    if (out_attr.n_dims != 4) {
        return false;
    }

    const int d1 = out_attr.dims[1];
    const int d2 = out_attr.dims[2];
    const int d3 = out_attr.dims[3];
    const int expected_c = label_count_hint > 0 ? label_count_hint + 5 : -1;

    if (expected_c > 5 && d1 == expected_c) {
        layout = DecodedOutputLayout{d2, d3, d1 - 5, true};
        return true;
    }
    if (expected_c > 5 && d3 == expected_c) {
        layout = DecodedOutputLayout{d1, d2, d3 - 5, false};
        return true;
    }

    const bool d1_candidate = d1 > 5;
    const bool d3_candidate = d3 > 5;
    if (d1_candidate && (!d3_candidate || d1 <= d3)) {
        layout = DecodedOutputLayout{d2, d3, d1 - 5, true};
        return layout.num_classes > 0;
    }
    if (d3_candidate) {
        layout = DecodedOutputLayout{d1, d2, d3 - 5, false};
        return layout.num_classes > 0;
    }
    return false;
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

std::vector<FastestDet> decode(const float* feat, int fh, int fw,
                               int orig_w, int orig_h, int num_classes, float conf_th,
                               bool is_nchw) {
    std::vector<FastestDet> preds;
    if (!feat || fh <= 0 || fw <= 0 || num_classes <= 0) {
        return preds;
    }
    const int C = 5 + num_classes;
    auto at = [&](int c, int h, int w) -> float {
        if (is_nchw) return feat[c * fh * fw + h * fw + w];
        return feat[(h * fw + w) * C + c];
    };
    for (int h = 0; h < fh; ++h) {
        for (int w = 0; w < fw; ++w) {
            float obj = at(0, h, w);
            float cls_score = at(5, h, w);
            int cls_id = 0;
            for (int c = 1; c < num_classes; ++c) {
                float v = at(5 + c, h, w);
                if (v > cls_score) {
                    cls_score = v;
                    cls_id = c;
                }
            }
            float score = std::pow(obj, 0.6f) * std::pow(cls_score, 0.4f);
            if (score < conf_th) continue;
            float x_off = tanh_fast(at(1, h, w));
            float y_off = tanh_fast(at(2, h, w));
            float bw = sigmoid(at(3, h, w));
            float bh = sigmoid(at(4, h, w));
            float cx = (w + x_off) / fw;
            float cy = (h + y_off) / fh;
            int x1 = int((cx - 0.5f * bw) * orig_w);
            int y1 = int((cy - 0.5f * bh) * orig_h);
            int x2 = int((cx + 0.5f * bw) * orig_w);
            int y2 = int((cy + 0.5f * bh) * orig_h);
            preds.push_back({x1, y1, x2, y2, score, cls_id});
        }
    }
    return preds;
}

bool load_model_data(const std::string& rknn_path, std::vector<char>& model) {
    std::ifstream f(rknn_path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        std::cerr << "[fastestdet_rknn] cannot open model: " << rknn_path << "\n";
        return false;
    }
    std::streamsize size = f.tellg();
    f.seekg(0, std::ios::beg);
    model.resize(static_cast<size_t>(size));
    if (!f.read(model.data(), size)) {
        std::cerr << "[fastestdet_rknn] read model failed\n";
        return false;
    }
    return true;
}

struct FastestDetRknnCache {
    rknn_context ctx = 0;
    rknn_input_output_num io_num{};
    rknn_tensor_attr in_attr{};
    std::string model_path;
    bool logged = false;
    bool layout_logged = false;

    ~FastestDetRknnCache() { reset(); }

    void reset() {
        if (ctx != 0) {
            rknn_destroy(ctx);
            ctx = 0;
        }
        io_num = rknn_input_output_num{};
        std::memset(&in_attr, 0, sizeof(in_attr));
        model_path.clear();
        logged = false;
        layout_logged = false;
    }

    bool ensure(const std::string& path) {
        if (ctx != 0 && model_path == path) return true;
        reset();

        std::vector<char> model;
        if (!load_model_data(path, model)) {
            return false;
        }
        if (rknn_init(&ctx, model.data(), model.size(), 0, nullptr) != RKNN_SUCC) {
            std::cerr << "[fastestdet_rknn] rknn_init failed\n";
            reset();
            return false;
        }
        if (rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)) != RKNN_SUCC) {
            std::cerr << "[fastestdet_rknn] query in/out num failed\n";
            reset();
            return false;
        }
        std::memset(&in_attr, 0, sizeof(in_attr));
        in_attr.index = 0;
        if (rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr)) != RKNN_SUCC) {
            std::cerr << "[fastestdet_rknn] query input attr failed\n";
            reset();
            return false;
        }

        model_path = path;
        logged = false;
        layout_logged = false;
        std::cout << "[fastestdet_rknn] context loaded: " << model_path << std::endl;
        return true;
    }
};

struct FastestDetRunResult {
    std::vector<FastestDet> dets;
    DecodedOutputLayout layout{};
};

bool run_fastestdet_once(rknn_context ctx,
                         const rknn_input_output_num& io_num,
                         const cv::Mat& bgr_image,
                         int in_w,
                         int in_h,
                         rknn_tensor_format in_fmt,
                         FastestDetInputMode input_mode,
                         float conf_th,
                         int label_count_hint,
                         FastestDetRunResult& out_result) {
    out_result = FastestDetRunResult{};

    std::vector<uint8_t> input_u8;
    std::vector<float> input_f32;

    rknn_input in;
    std::memset(&in, 0, sizeof(in));
    in.index = 0;
    in.fmt = in_fmt;
    if (input_mode == FastestDetInputMode::FloatNorm) {
        input_f32 = (in_fmt == RKNN_TENSOR_NCHW)
            ? preprocess_nchw_float(bgr_image, in_w, in_h)
            : preprocess_nhwc_float(bgr_image, in_w, in_h);
        in.type = RKNN_TENSOR_FLOAT32;
        in.size = input_f32.size() * sizeof(float);
        in.buf = input_f32.data();
    } else {
        input_u8 = (in_fmt == RKNN_TENSOR_NCHW)
            ? preprocess_nchw_uint8(bgr_image, in_w, in_h)
            : preprocess_nhwc_uint8(bgr_image, in_w, in_h);
        in.type = RKNN_TENSOR_UINT8;
        in.size = input_u8.size() * sizeof(uint8_t);
        in.buf = input_u8.data();
    }

    if (rknn_inputs_set(ctx, 1, &in) != RKNN_SUCC) {
        std::cerr << "[fastestdet_rknn] inputs_set failed"
                  << " mode=" << input_mode_name(input_mode) << "\n";
        return false;
    }

    // Pin detection to NPU core 1 to avoid contention with lite-mono on core 0
    (void)rknn_set_core_mask(ctx, RKNN_NPU_CORE_1);

    if (rknn_run(ctx, nullptr) != RKNN_SUCC) {
        std::cerr << "[fastestdet_rknn] rknn_run failed"
                  << " mode=" << input_mode_name(input_mode) << "\n";
        return false;
    }

    std::vector<rknn_output> outs(io_num.n_output);
    for (auto& o : outs) {
        o.want_float = 1;
        o.is_prealloc = 0;
    }
    if (rknn_outputs_get(ctx, io_num.n_output, outs.data(), nullptr) != RKNN_SUCC) {
        std::cerr << "[fastestdet_rknn] outputs_get failed"
                  << " mode=" << input_mode_name(input_mode) << "\n";
        return false;
    }

    rknn_tensor_attr out_attr;
    std::memset(&out_attr, 0, sizeof(out_attr));
    out_attr.index = 0;
    if (rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attr, sizeof(out_attr)) != RKNN_SUCC) {
        std::cerr << "[fastestdet_rknn] query output attr failed"
                  << " mode=" << input_mode_name(input_mode) << "\n";
        rknn_outputs_release(ctx, io_num.n_output, outs.data());
        return false;
    }

    if (!infer_output_layout(out_attr, label_count_hint, out_result.layout)) {
        std::cerr << "[fastestdet_rknn] unsupported output layout dims=";
        for (int i = 0; i < static_cast<int>(out_attr.n_dims); ++i) {
            std::cerr << out_attr.dims[i] << (i + 1 == static_cast<int>(out_attr.n_dims) ? "" : "x");
        }
        std::cerr << " mode=" << input_mode_name(input_mode) << "\n";
        rknn_outputs_release(ctx, io_num.n_output, outs.data());
        return false;
    }

    const float* feat = static_cast<const float*>(outs[0].buf);
    out_result.dets = nms(
        decode(feat,
               out_result.layout.fh,
               out_result.layout.fw,
               bgr_image.cols,
               bgr_image.rows,
               out_result.layout.num_classes,
               conf_th,
               out_result.layout.is_nchw),
        0.45f);

    rknn_outputs_release(ctx, io_num.n_output, outs.data());
    return true;
}

} // namespace

bool infer_fastestdet_rknn(const std::string& rknn_path,
                           const cv::Mat& bgr_image,
                           const std::vector<std::string>& labels,
                           float conf_th,
                           std::vector<FastestDet>& results,
                           const std::string& save_path,
                           cv::Mat* vis_out) {
    results.clear();
    if (bgr_image.empty()) {
        std::cerr << "[fastestdet_rknn] input image is empty\n";
        return false;
    }

    static thread_local FastestDetRknnCache cache;
    if (!cache.ensure(rknn_path)) {
        return false;
    }
    rknn_context ctx = cache.ctx;
    const rknn_input_output_num io_num = cache.io_num;
    rknn_tensor_attr in_attr = cache.in_attr;

    if (!cache.logged) {
        std::cout << "[fastestdet] input type=" << get_type_string(in_attr.type)
                  << "(" << in_attr.type << ")"
                  << " fmt=" << get_format_string(in_attr.fmt)
                  << "(" << in_attr.fmt << ")"
                  << " qnt_type=" << get_qnt_type_string(in_attr.qnt_type)
                  << "(" << in_attr.qnt_type << ")"
                  << " scale=" << in_attr.scale << " zp=" << in_attr.zp
                  << " n_dims=" << in_attr.n_dims << " dims=";
        for (int i = 0; i < (int)in_attr.n_dims; ++i) std::cout << in_attr.dims[i] << (i+1==in_attr.n_dims?"" : "x");
        std::cout << " size=" << in_attr.size << std::endl;
        cache.logged = true;
    }
    // derive H/W from queried input layout; fallback to 480x480
    int in_h = 480, in_w = 480;
    rknn_tensor_format in_fmt = in_attr.fmt;
    if (in_attr.n_dims == 4) {
        if (in_fmt == RKNN_TENSOR_NCHW) {
            in_h = in_attr.dims[2];
            in_w = in_attr.dims[3];
        } else if (in_fmt == RKNN_TENSOR_NHWC) {
            in_h = in_attr.dims[1];
            in_w = in_attr.dims[2];
        } else if (in_attr.dims[1] == 3) { // fallback: infer by channel position
            in_fmt = RKNN_TENSOR_NCHW;
            in_h = in_attr.dims[2];
            in_w = in_attr.dims[3];
        } else if (in_attr.dims[3] == 3) {
            in_fmt = RKNN_TENSOR_NHWC;
            in_h = in_attr.dims[1];
            in_w = in_attr.dims[2];
        }
    }
    if (in_h <= 0 || in_w <= 0) {
        in_h = 480;
        in_w = 480;
    }

    // For RKNN exports, qnt_type is a stronger hint than in_attr.type:
    // some FP16 inputs still expect raw uint8 with runtime normalize enabled.
    const bool prefer_uint8 =
        in_attr.qnt_type != RKNN_TENSOR_QNT_NONE ||
        in_attr.type == RKNN_TENSOR_UINT8 ||
        in_attr.type == RKNN_TENSOR_INT8;

    FastestDetRunResult primary_result;
    const FastestDetInputMode primary_mode =
        prefer_uint8 ? FastestDetInputMode::Uint8Raw : FastestDetInputMode::FloatNorm;
    if (!run_fastestdet_once(ctx, io_num, bgr_image, in_w, in_h, in_fmt, primary_mode,
                             conf_th, static_cast<int>(labels.size()), primary_result)) {
        cache.reset();
        return false;
    }

    FastestDetRunResult chosen_result = primary_result;
    FastestDetInputMode chosen_mode = primary_mode;
    const FastestDetInputMode fallback_mode =
        primary_mode == FastestDetInputMode::Uint8Raw
            ? FastestDetInputMode::FloatNorm
            : FastestDetInputMode::Uint8Raw;
    if (chosen_result.dets.empty()) {
        FastestDetRunResult fallback_result;
        if (run_fastestdet_once(ctx, io_num, bgr_image, in_w, in_h, in_fmt, fallback_mode,
                                conf_th, static_cast<int>(labels.size()), fallback_result) &&
            !fallback_result.dets.empty()) {
            chosen_result = std::move(fallback_result);
            chosen_mode = fallback_mode;
            std::cout << "[fastestdet_rknn] fallback_input=" << input_mode_name(fallback_mode)
                      << " replaced primary=" << input_mode_name(primary_mode)
                      << " dets=" << chosen_result.dets.size() << std::endl;
        }
    }
    results = chosen_result.dets;

    if (!cache.layout_logged) {
        std::cout << "[fastestdet] run input=" << input_mode_name(chosen_mode)
                  << " output_layout=" << (chosen_result.layout.is_nchw ? "NCHW" : "NHWC")
                  << " classes=" << chosen_result.layout.num_classes
                  << " fmap=" << chosen_result.layout.fh << "x" << chosen_result.layout.fw
                  << std::endl;
        cache.layout_logged = true;
    }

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
    return true;
}
