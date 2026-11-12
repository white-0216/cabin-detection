#include "infer_ultraface_rknn.h"

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <rknn_api.h>

#include "../example/ultraface_common.h"

namespace {

constexpr int kDefaultInputW = 320;
constexpr int kDefaultInputH = 240;

enum class UltraFaceInputMode {
    Uint8Raw,
    FloatNorm,
};

const char* input_mode_name(UltraFaceInputMode mode) {
    switch (mode) {
    case UltraFaceInputMode::Uint8Raw:
        return "uint8_raw";
    case UltraFaceInputMode::FloatNorm:
        return "float_norm";
    }
    return "unknown";
}

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamsize size = f.tellg();
    f.seekg(0, std::ios::beg);
    if (size <= 0) return false;
    out.resize(static_cast<size_t>(size));
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), size));
}

std::vector<int64_t> attr_dims_to_vector(const rknn_tensor_attr& attr) {
    std::vector<int64_t> dims;
    dims.reserve(attr.n_dims);
    for (uint32_t i = 0; i < attr.n_dims; ++i) {
        dims.push_back(static_cast<int64_t>(attr.dims[i]));
    }
    return dims;
}

bool extract_outputs(const std::vector<rknn_tensor_attr>& attrs,
                     const std::vector<rknn_output>& outputs,
                     size_t num_priors,
                     std::vector<float>& out_scores,
                     std::vector<float>& out_boxes) {
    out_scores.clear();
    out_boxes.clear();

    for (size_t i = 0; i < outputs.size(); ++i) {
        const std::string name = ultraface::ToLower(attrs[i].name ? attrs[i].name : "");
        const std::vector<int64_t> dims = attr_dims_to_vector(attrs[i]);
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
        const std::vector<int64_t> dims = attr_dims_to_vector(attrs[i]);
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

struct UltraFaceRknnCache {
    rknn_context ctx{0};
    rknn_input_output_num io_num{};
    rknn_tensor_attr input_attr{};
    std::vector<rknn_tensor_attr> output_attrs;
    std::string model_path;
    bool logged{false};
    bool run_logged{false};

    ~UltraFaceRknnCache() { reset(); }

    void reset() {
        if (ctx != 0) {
            rknn_destroy(ctx);
            ctx = 0;
        }
        io_num = rknn_input_output_num{};
        std::memset(&input_attr, 0, sizeof(input_attr));
        output_attrs.clear();
        model_path.clear();
        logged = false;
        run_logged = false;
    }

    bool ensure(const std::string& path) {
        if (ctx != 0 && model_path == path) return true;
        reset();

        std::vector<uint8_t> model_data;
        if (!read_file(path, model_data)) {
            std::cerr << "[ultraface rknn] failed to read model: " << path << std::endl;
            return false;
        }

        if (rknn_init(&ctx, model_data.data(), static_cast<uint32_t>(model_data.size()), 0, nullptr) != RKNN_SUCC) {
            std::cerr << "[ultraface rknn] rknn_init failed" << std::endl;
            reset();
            return false;
        }
        if (rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)) != RKNN_SUCC ||
            io_num.n_input < 1 || io_num.n_output < 2) {
            std::cerr << "[ultraface rknn] query in/out num failed" << std::endl;
            reset();
            return false;
        }

        std::memset(&input_attr, 0, sizeof(input_attr));
        input_attr.index = 0;
        if (rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &input_attr, sizeof(input_attr)) != RKNN_SUCC) {
            std::cerr << "[ultraface rknn] query input attr failed" << std::endl;
            reset();
            return false;
        }

        output_attrs.resize(io_num.n_output);
        for (uint32_t i = 0; i < io_num.n_output; ++i) {
            std::memset(&output_attrs[i], 0, sizeof(rknn_tensor_attr));
            output_attrs[i].index = i;
            if (rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &output_attrs[i], sizeof(rknn_tensor_attr)) != RKNN_SUCC) {
                std::cerr << "[ultraface rknn] query output attr failed" << std::endl;
                reset();
                return false;
            }
        }

        model_path = path;
        logged = false;
        run_logged = false;
        std::cout << "[ultraface rknn] context loaded: " << model_path << std::endl;
        return true;
    }
};

void get_input_layout(const rknn_tensor_attr& input_attr, int& input_h, int& input_w, bool& use_nhwc) {
    input_h = kDefaultInputH;
    input_w = kDefaultInputW;
    use_nhwc = true;

    if (input_attr.n_dims < 4) return;

    if (input_attr.fmt == RKNN_TENSOR_NCHW) {
        if (input_attr.dims[2] > 0) input_h = static_cast<int>(input_attr.dims[2]);
        if (input_attr.dims[3] > 0) input_w = static_cast<int>(input_attr.dims[3]);
        use_nhwc = false;
        return;
    }
    if (input_attr.fmt == RKNN_TENSOR_NHWC) {
        if (input_attr.dims[1] > 0) input_h = static_cast<int>(input_attr.dims[1]);
        if (input_attr.dims[2] > 0) input_w = static_cast<int>(input_attr.dims[2]);
        use_nhwc = true;
        return;
    }
    if (input_attr.dims[1] == 3) {
        if (input_attr.dims[2] > 0) input_h = static_cast<int>(input_attr.dims[2]);
        if (input_attr.dims[3] > 0) input_w = static_cast<int>(input_attr.dims[3]);
        use_nhwc = false;
        return;
    }
    if (input_attr.dims[3] == 3) {
        if (input_attr.dims[1] > 0) input_h = static_cast<int>(input_attr.dims[1]);
        if (input_attr.dims[2] > 0) input_w = static_cast<int>(input_attr.dims[2]);
        use_nhwc = true;
    }
}

bool run_ultraface_once(UltraFaceRknnCache& cache,
                        const cv::Mat& bgr_image,
                        int input_w,
                        int input_h,
                        bool use_nhwc,
                        UltraFaceInputMode input_mode,
                        const std::vector<cv::Vec4f>& priors,
                        float conf_th,
                        float iou_threshold,
                        int candidate_size,
                        int top_k,
                        std::vector<UltraFaceResult>& out_results,
                        double& out_infer_ms) {
    out_results.clear();
    out_infer_ms = 0.0;

    std::vector<uint8_t> input_u8;
    std::vector<float> input_f32;
    rknn_input input{};
    input.index = 0;
    input.pass_through = 0;
    input.fmt = use_nhwc ? RKNN_TENSOR_NHWC : RKNN_TENSOR_NCHW;
    if (input_mode == UltraFaceInputMode::Uint8Raw) {
        input_u8 = ultraface::PreprocessRknnU8(bgr_image, input_w, input_h, use_nhwc);
        input.type = RKNN_TENSOR_UINT8;
        input.size = static_cast<uint32_t>(input_u8.size() * sizeof(uint8_t));
        input.buf = input_u8.data();
    } else {
        input_f32 = ultraface::PreprocessRknnF32(bgr_image, input_w, input_h, use_nhwc);
        input.type = RKNN_TENSOR_FLOAT32;
        input.size = static_cast<uint32_t>(input_f32.size() * sizeof(float));
        input.buf = input_f32.data();
    }

    if (rknn_inputs_set(cache.ctx, 1, &input) != RKNN_SUCC) {
        std::cerr << "[ultraface rknn] rknn_inputs_set failed"
                  << " mode=" << input_mode_name(input_mode) << std::endl;
        return false;
    }

    std::vector<rknn_output> outputs(cache.io_num.n_output);
    for (auto& out : outputs) {
        std::memset(&out, 0, sizeof(out));
        out.want_float = 1;
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (rknn_run(cache.ctx, nullptr) != RKNN_SUCC) {
        std::cerr << "[ultraface rknn] rknn_run failed"
                  << " mode=" << input_mode_name(input_mode) << std::endl;
        return false;
    }
    if (rknn_outputs_get(cache.ctx, cache.io_num.n_output, outputs.data(), nullptr) != RKNN_SUCC) {
        std::cerr << "[ultraface rknn] rknn_outputs_get failed"
                  << " mode=" << input_mode_name(input_mode) << std::endl;
        return false;
    }
    const auto t1 = std::chrono::steady_clock::now();
    out_infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<float> scores;
    std::vector<float> raw_boxes;
    if (!extract_outputs(cache.output_attrs, outputs, priors.size(), scores, raw_boxes)) {
        std::cerr << "[ultraface rknn] failed to identify outputs"
                  << " mode=" << input_mode_name(input_mode) << std::endl;
        rknn_outputs_release(cache.ctx, cache.io_num.n_output, outputs.data());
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
    out_results = convert_results(detections);
    rknn_outputs_release(cache.ctx, cache.io_num.n_output, outputs.data());
    return true;
}

}  // namespace

bool infer_ultraface_rknn(const std::string& model_path,
                          const cv::Mat& bgr_image,
                          float conf_th,
                          std::vector<UltraFaceResult>& results,
                          const char* target,
                          float iou_threshold,
                          int candidate_size,
                          int top_k,
                          const std::string& save_path,
                          cv::Mat* vis_out) {
    (void)target;
    results.clear();
    if (bgr_image.empty()) {
        std::cerr << "[ultraface rknn] input image is empty\n";
        return false;
    }

    static thread_local UltraFaceRknnCache cache;
    if (!cache.ensure(model_path)) {
        return false;
    }

    if (!cache.logged) {
        std::cout << "[ultraface rknn] input type=" << get_type_string(cache.input_attr.type)
                  << "(" << cache.input_attr.type << ")"
                  << " fmt=" << get_format_string(cache.input_attr.fmt)
                  << "(" << cache.input_attr.fmt << ")"
                  << " qnt_type=" << get_qnt_type_string(cache.input_attr.qnt_type)
                  << "(" << cache.input_attr.qnt_type << ")"
                  << " scale=" << cache.input_attr.scale
                  << " zp=" << cache.input_attr.zp
                  << std::endl;
        cache.logged = true;
    }

    int input_h = kDefaultInputH;
    int input_w = kDefaultInputW;
    bool use_nhwc = true;
    get_input_layout(cache.input_attr, input_h, input_w, use_nhwc);

    const std::vector<cv::Vec4f> priors = ultraface::GeneratePriors(input_w, input_h);
    const bool prefer_uint8 =
        cache.input_attr.qnt_type != RKNN_TENSOR_QNT_NONE ||
        cache.input_attr.type == RKNN_TENSOR_UINT8 ||
        cache.input_attr.type == RKNN_TENSOR_INT8;

    const UltraFaceInputMode primary_mode =
        prefer_uint8 ? UltraFaceInputMode::Uint8Raw : UltraFaceInputMode::FloatNorm;
    const UltraFaceInputMode fallback_mode =
        primary_mode == UltraFaceInputMode::Uint8Raw
            ? UltraFaceInputMode::FloatNorm
            : UltraFaceInputMode::Uint8Raw;

    double infer_ms = 0.0;
    if (!run_ultraface_once(cache, bgr_image, input_w, input_h, use_nhwc, primary_mode, priors,
                            conf_th, iou_threshold, candidate_size, top_k, results, infer_ms)) {
        cache.reset();
        return false;
    }

    UltraFaceInputMode chosen_mode = primary_mode;
    if (results.empty()) {
        std::vector<UltraFaceResult> fallback_results;
        double fallback_ms = 0.0;
        if (run_ultraface_once(cache, bgr_image, input_w, input_h, use_nhwc, fallback_mode, priors,
                               conf_th, iou_threshold, candidate_size, top_k,
                               fallback_results, fallback_ms) &&
            !fallback_results.empty()) {
            results = std::move(fallback_results);
            infer_ms = fallback_ms;
            chosen_mode = fallback_mode;
            std::cout << "[ultraface rknn] fallback_input=" << input_mode_name(fallback_mode)
                      << " replaced primary=" << input_mode_name(primary_mode)
                      << " faces=" << results.size() << std::endl;
        }
    }

    if (vis_out || !save_path.empty()) {
        const std::vector<ultraface::Detection> detections = convert_detections(results);
        const cv::Mat vis = ultraface::DrawDetections(
            bgr_image, detections, std::vector<std::string>{"background", "face"});
        if (vis_out) *vis_out = vis;
        if (!save_path.empty()) cv::imwrite(save_path, vis);
    }

    if (!cache.run_logged) {
        std::cout << "[ultraface rknn] run input=" << input_mode_name(chosen_mode)
                  << " input=" << input_w << "x" << input_h
                  << " layout=" << (use_nhwc ? "nhwc" : "nchw")
                  << std::endl;
        cache.run_logged = true;
    }
    std::cout << "[ultraface rknn] faces=" << results.size()
              << " time=" << infer_ms << " ms"
              << " input=" << input_w << "x" << input_h
              << " layout=" << (use_nhwc ? "nhwc" : "nchw")
              << " input_type=" << input_mode_name(chosen_mode)
              << std::endl;
    return true;
}
