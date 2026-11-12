#include "infer_mtcnn_onnx.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace {

namespace fs = std::filesystem;

constexpr float kPixelNormOffset = 127.5f;
constexpr float kPixelNormScale = 0.0078125f;
constexpr float kScaleFactor = 0.709f;
constexpr std::array<float, 3> kStageThresholds{{0.6f, 0.7f, 0.7f}};

struct MtcnnPaths {
    std::string root;
    std::string pnet;
    std::string rnet;
    std::string onet;
};

struct FaceBox {
    float x1{0.f};
    float y1{0.f};
    float x2{0.f};
    float y2{0.f};
    float score{0.f};
    std::array<float, 4> reg{{0.f, 0.f, 0.f, 0.f}};
};

struct MtcnnSessionCache {
    std::unique_ptr<Ort::Session> pnet;
    std::unique_ptr<Ort::Session> rnet;
    std::unique_ptr<Ort::Session> onet;
    MtcnnPaths paths;

    void reset() {
        pnet.reset();
        rnet.reset();
        onet.reset();
        paths = MtcnnPaths{};
    }
};

bool looks_like_mtcnn_model_source(const std::string& model_hint, MtcnnPaths& out) {
    out = MtcnnPaths{};
    if (model_hint.empty()) {
        return false;
    }

    std::error_code ec;
    const fs::path hint(model_hint);
    std::vector<fs::path> candidates;
    if (fs::is_directory(hint, ec)) {
        candidates.push_back(hint);
        candidates.push_back(hint / "mtcnn_ort");
        candidates.push_back(hint / "mtcnn-onnxruntime-main" / "mtcnn_ort");
    } else {
        candidates.push_back(hint.parent_path());
        candidates.push_back(hint.parent_path() / "mtcnn_ort");
    }

    for (const auto& dir : candidates) {
        if (dir.empty()) {
            continue;
        }
        const fs::path pnet = dir / "pnet.onnx";
        const fs::path rnet = dir / "rnet.onnx";
        const fs::path onet = dir / "onet.onnx";
        if (fs::exists(pnet, ec) && fs::exists(rnet, ec) && fs::exists(onet, ec)) {
            out.root = dir.string();
            out.pnet = pnet.string();
            out.rnet = rnet.string();
            out.onet = onet.string();
            return true;
        }
    }
    return false;
}

bool ensure_sessions(const std::string& model_hint, MtcnnSessionCache& cache, Ort::Env& env) {
    MtcnnPaths resolved;
    if (!looks_like_mtcnn_model_source(model_hint, resolved)) {
        std::cerr << "[mtcnn onnx] failed to resolve pnet/rnet/onet from: " << model_hint << std::endl;
        return false;
    }
    if (cache.pnet && cache.rnet && cache.onet && cache.paths.root == resolved.root) {
        return true;
    }

    cache.reset();
    Ort::SessionOptions opts;
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.SetIntraOpNumThreads(1);
    cache.pnet = std::make_unique<Ort::Session>(env, resolved.pnet.c_str(), opts);
    cache.rnet = std::make_unique<Ort::Session>(env, resolved.rnet.c_str(), opts);
    cache.onet = std::make_unique<Ort::Session>(env, resolved.onet.c_str(), opts);
    cache.paths = resolved;

    std::cout << "[mtcnn onnx] sessions loaded from " << cache.paths.root << std::endl;
    return true;
}

std::vector<float> mat_to_nhwc_vector(const cv::Mat& mat) {
    cv::Mat continuous = mat;
    if (!continuous.isContinuous()) {
        continuous = continuous.clone();
    }
    const size_t count = continuous.total() * continuous.channels();
    std::vector<float> out(count);
    std::memcpy(out.data(), continuous.ptr<float>(), count * sizeof(float));
    return out;
}

cv::Mat bgr_to_rgb_normalized(const cv::Mat& bgr) {
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    cv::Mat rgb_f32;
    rgb.convertTo(rgb_f32, CV_32FC3, kPixelNormScale, -kPixelNormOffset * kPixelNormScale);
    return rgb_f32;
}

bool run_onnx_session(Ort::Session& session,
                      const std::vector<float>& input_data,
                      const std::vector<int64_t>& input_shape,
                      std::vector<Ort::Value>& outputs) {
    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name_ptr = session.GetInputNameAllocated(0, allocator);
    const char* input_name = input_name_ptr.get();

    std::vector<const char*> output_names;
    std::vector<Ort::AllocatedStringPtr> output_name_ptrs;
    const size_t output_count = session.GetOutputCount();
    output_names.reserve(output_count);
    output_name_ptrs.reserve(output_count);
    for (size_t i = 0; i < output_count; ++i) {
        output_name_ptrs.push_back(session.GetOutputNameAllocated(i, allocator));
        output_names.push_back(output_name_ptrs.back().get());
    }

    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info,
        const_cast<float*>(input_data.data()),
        input_data.size(),
        input_shape.data(),
        input_shape.size());

    outputs = session.Run(
        Ort::RunOptions{nullptr},
        &input_name,
        &input_tensor,
        1,
        output_names.data(),
        output_names.size());
    return outputs.size() == output_count;
}

std::vector<float> compute_scales(int width, int height, int min_face_size) {
    std::vector<float> scales;
    min_face_size = std::max(12, min_face_size);
    const float m = 12.f / static_cast<float>(min_face_size);
    float min_layer = std::min(width, height) * m;
    float scale = m;
    while (min_layer >= 12.f) {
        scales.push_back(scale);
        min_layer *= kScaleFactor;
        scale *= kScaleFactor;
    }
    return scales;
}

std::vector<int> nms(const std::vector<FaceBox>& boxes, float threshold, bool use_min) {
    std::vector<int> picks;
    if (boxes.empty()) {
        return picks;
    }

    std::vector<int> order(boxes.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return boxes[a].score < boxes[b].score;
    });

    while (!order.empty()) {
        const int i = order.back();
        order.pop_back();
        picks.push_back(i);

        std::vector<int> remaining;
        remaining.reserve(order.size());
        const float area_i = (boxes[i].x2 - boxes[i].x1 + 1.f) * (boxes[i].y2 - boxes[i].y1 + 1.f);
        for (int j : order) {
            const float xx1 = std::max(boxes[i].x1, boxes[j].x1);
            const float yy1 = std::max(boxes[i].y1, boxes[j].y1);
            const float xx2 = std::min(boxes[i].x2, boxes[j].x2);
            const float yy2 = std::min(boxes[i].y2, boxes[j].y2);
            const float w = std::max(0.f, xx2 - xx1 + 1.f);
            const float h = std::max(0.f, yy2 - yy1 + 1.f);
            const float inter = w * h;
            const float area_j = (boxes[j].x2 - boxes[j].x1 + 1.f) * (boxes[j].y2 - boxes[j].y1 + 1.f);
            float overlap = 0.f;
            if (use_min) {
                overlap = inter / std::max(1e-6f, std::min(area_i, area_j));
            } else {
                overlap = inter / std::max(1e-6f, area_i + area_j - inter);
            }
            if (overlap <= threshold) {
                remaining.push_back(j);
            }
        }
        order.swap(remaining);
    }
    return picks;
}

void rerec(std::vector<FaceBox>& boxes) {
    for (auto& box : boxes) {
        const float h = box.y2 - box.y1;
        const float w = box.x2 - box.x1;
        const float max_side = std::max(w, h);
        box.x1 = box.x1 + w * 0.5f - max_side * 0.5f;
        box.y1 = box.y1 + h * 0.5f - max_side * 0.5f;
        box.x2 = box.x1 + max_side;
        box.y2 = box.y1 + max_side;
    }
}

void bbreg(std::vector<FaceBox>& boxes, const std::vector<std::array<float, 4>>& regs) {
    if (boxes.size() != regs.size()) {
        return;
    }
    for (size_t i = 0; i < boxes.size(); ++i) {
        const float w = boxes[i].x2 - boxes[i].x1 + 1.f;
        const float h = boxes[i].y2 - boxes[i].y1 + 1.f;
        boxes[i].x1 += regs[i][0] * w;
        boxes[i].y1 += regs[i][1] * h;
        boxes[i].x2 += regs[i][2] * w;
        boxes[i].y2 += regs[i][3] * h;
    }
}

void truncate_box_coords(std::vector<FaceBox>& boxes) {
    for (auto& box : boxes) {
        box.x1 = std::trunc(box.x1);
        box.y1 = std::trunc(box.y1);
        box.x2 = std::trunc(box.x2);
        box.y2 = std::trunc(box.y2);
    }
}

bool extract_padded_patch(const cv::Mat& rgb,
                          const FaceBox& box,
                          int target_size,
                          cv::Mat& out_patch) {
    // Match the reference Python MTCNN implementation: boxes are 1-based inclusive.
    const int w = rgb.cols;
    const int h = rgb.rows;
    int x = static_cast<int>(box.x1);
    int y = static_cast<int>(box.y1);
    int ex = static_cast<int>(box.x2);
    int ey = static_cast<int>(box.y2);
    int tmpw = ex - x + 1;
    int tmph = ey - y + 1;
    if (tmpw <= 0 || tmph <= 0) {
        return false;
    }

    int dx = 1;
    int dy = 1;
    int edx = tmpw;
    int edy = tmph;

    if (ex > w) {
        edx = -ex + w + tmpw;
        ex = w;
    }
    if (ey > h) {
        edy = -ey + h + tmph;
        ey = h;
    }
    if (x < 1) {
        dx = 2 - x;
        x = 1;
    }
    if (y < 1) {
        dy = 2 - y;
        y = 1;
    }
    if (x > ex || y > ey || dx > edx || dy > edy) {
        return false;
    }

    cv::Mat tmp = cv::Mat::zeros(tmph, tmpw, CV_8UC3);
    const cv::Rect src_roi(x - 1, y - 1, ex - x + 1, ey - y + 1);
    const cv::Rect dst_roi(dx - 1, dy - 1, edx - dx + 1, edy - dy + 1);
    if (src_roi.width <= 0 || src_roi.height <= 0 || dst_roi.width <= 0 || dst_roi.height <= 0) {
        return false;
    }
    rgb(src_roi).copyTo(tmp(dst_roi));
    cv::resize(tmp, out_patch, cv::Size(target_size, target_size), 0, 0, cv::INTER_AREA);
    return true;
}

std::vector<float> build_batch_input(const cv::Mat& rgb,
                                     const std::vector<FaceBox>& boxes,
                                     int target_size,
                                     std::vector<int>* kept_indices) {
    std::vector<float> batch;
    if (kept_indices) {
        kept_indices->clear();
    }
    batch.reserve(boxes.size() * target_size * target_size * 3);

    for (size_t i = 0; i < boxes.size(); ++i) {
        cv::Mat patch_u8;
        if (!extract_padded_patch(rgb, boxes[i], target_size, patch_u8)) {
            continue;
        }
        cv::Mat patch_f32;
        patch_u8.convertTo(patch_f32, CV_32FC3, kPixelNormScale, -kPixelNormOffset * kPixelNormScale);
        cv::Mat patch_transposed;
        cv::transpose(patch_f32, patch_transposed);
        std::vector<float> patch_vec = mat_to_nhwc_vector(patch_transposed);
        batch.insert(batch.end(), patch_vec.begin(), patch_vec.end());
        if (kept_indices) {
            kept_indices->push_back(static_cast<int>(i));
        }
    }
    return batch;
}

std::vector<FaceBox> apply_pick(const std::vector<FaceBox>& boxes, const std::vector<int>& pick) {
    std::vector<FaceBox> out;
    out.reserve(pick.size());
    for (int idx : pick) {
        out.push_back(boxes[idx]);
    }
    return out;
}

std::vector<std::array<float, 4>> apply_pick_regs(const std::vector<std::array<float, 4>>& regs,
                                                  const std::vector<int>& pick) {
    std::vector<std::array<float, 4>> out;
    out.reserve(pick.size());
    for (int idx : pick) {
        out.push_back(regs[idx]);
    }
    return out;
}

std::vector<std::array<cv::Point2f, 5>> apply_pick_landmarks(const std::vector<std::array<cv::Point2f, 5>>& landmarks,
                                                             const std::vector<int>& pick) {
    std::vector<std::array<cv::Point2f, 5>> out;
    out.reserve(pick.size());
    for (int idx : pick) {
        out.push_back(landmarks[idx]);
    }
    return out;
}

std::vector<FaceBox> stage1(Ort::Session& pnet,
                            const cv::Mat& bgr_u8,
                            int min_face_size) {
    std::vector<FaceBox> total_boxes;
    const std::vector<float> scales = compute_scales(bgr_u8.cols, bgr_u8.rows, min_face_size);

    for (float scale : scales) {
        const int scaled_w = std::max(1, static_cast<int>(std::ceil(bgr_u8.cols * scale)));
        const int scaled_h = std::max(1, static_cast<int>(std::ceil(bgr_u8.rows * scale)));
        cv::Mat scaled_bgr;
        cv::resize(bgr_u8, scaled_bgr, cv::Size(scaled_w, scaled_h), 0, 0, cv::INTER_AREA);
        cv::Mat scaled_f32 = bgr_to_rgb_normalized(scaled_bgr);
        cv::Mat transposed;
        cv::transpose(scaled_f32, transposed);
        const std::vector<float> input_data = mat_to_nhwc_vector(transposed);
        const std::vector<int64_t> input_shape{1, transposed.rows, transposed.cols, 3};

        std::vector<Ort::Value> outputs;
        if (!run_onnx_session(pnet, input_data, input_shape, outputs) || outputs.size() != 2) {
            continue;
        }

        const auto reg_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        const auto prob_shape = outputs[1].GetTensorTypeAndShapeInfo().GetShape();
        if (reg_shape.size() != 4 || prob_shape.size() != 4) {
            continue;
        }

        const int out_w = static_cast<int>(reg_shape[1]);
        const int out_h = static_cast<int>(reg_shape[2]);
        const float* reg = outputs[0].GetTensorData<float>();
        const float* prob = outputs[1].GetTensorData<float>();
        std::vector<FaceBox> boxes;
        boxes.reserve(static_cast<size_t>(out_w) * static_cast<size_t>(out_h) / 4);

        for (int y = 0; y < out_h; ++y) {
            for (int x = 0; x < out_w; ++x) {
                const size_t prob_idx = (static_cast<size_t>(x) * out_h + y) * 2 + 1;
                const float score = prob[prob_idx];
                if (score < kStageThresholds[0]) {
                    continue;
                }
                const size_t reg_idx = (static_cast<size_t>(x) * out_h + y) * 4;
                FaceBox box;
                box.x1 = std::trunc((2.f * x + 1.f) / scale);
                box.y1 = std::trunc((2.f * y + 1.f) / scale);
                box.x2 = std::trunc((2.f * x + 12.f) / scale);
                box.y2 = std::trunc((2.f * y + 12.f) / scale);
                box.score = score;
                box.reg = {{reg[reg_idx + 0], reg[reg_idx + 1], reg[reg_idx + 2], reg[reg_idx + 3]}};
                boxes.push_back(box);
            }
        }

        const std::vector<int> pick = nms(boxes, 0.5f, false);
        const std::vector<FaceBox> picked = apply_pick(boxes, pick);
        total_boxes.insert(total_boxes.end(), picked.begin(), picked.end());
    }

    if (total_boxes.empty()) {
        return total_boxes;
    }

    const std::vector<int> pick = nms(total_boxes, 0.7f, false);
    total_boxes = apply_pick(total_boxes, pick);
    for (auto& box : total_boxes) {
        const float regw = box.x2 - box.x1;
        const float regh = box.y2 - box.y1;
        box.x1 = box.x1 + box.reg[0] * regw;
        box.y1 = box.y1 + box.reg[1] * regh;
        box.x2 = box.x2 + box.reg[2] * regw;
        box.y2 = box.y2 + box.reg[3] * regh;
    }
    rerec(total_boxes);
    truncate_box_coords(total_boxes);
    return total_boxes;
}

std::vector<FaceBox> stage2(Ort::Session& rnet,
                            const cv::Mat& rgb_u8,
                            const std::vector<FaceBox>& input_boxes) {
    if (input_boxes.empty()) {
        return {};
    }
    std::vector<int> kept_indices;
    const std::vector<float> batch = build_batch_input(rgb_u8, input_boxes, 24, &kept_indices);
    if (kept_indices.empty()) {
        return {};
    }

    std::vector<FaceBox> boxes;
    boxes.reserve(kept_indices.size());
    for (int idx : kept_indices) {
        boxes.push_back(input_boxes[idx]);
    }

    std::vector<Ort::Value> outputs;
    const std::vector<int64_t> input_shape{static_cast<int64_t>(boxes.size()), 24, 24, 3};
    if (!run_onnx_session(rnet, batch, input_shape, outputs) || outputs.size() != 2) {
        return {};
    }

    const float* reg = outputs[0].GetTensorData<float>();
    const float* prob = outputs[1].GetTensorData<float>();
    std::vector<FaceBox> passed;
    std::vector<std::array<float, 4>> regs;
    for (size_t i = 0; i < boxes.size(); ++i) {
        const float score = prob[i * 2 + 1];
        if (score <= kStageThresholds[1]) {
            continue;
        }
        FaceBox box = boxes[i];
        box.score = score;
        passed.push_back(box);
        regs.push_back({{reg[i * 4 + 0], reg[i * 4 + 1], reg[i * 4 + 2], reg[i * 4 + 3]}});
    }
    if (passed.empty()) {
        return {};
    }

    const std::vector<int> pick = nms(passed, 0.7f, false);
    passed = apply_pick(passed, pick);
    regs = apply_pick_regs(regs, pick);
    bbreg(passed, regs);
    rerec(passed);
    return passed;
}

bool stage3(Ort::Session& onet,
            const cv::Mat& rgb_u8,
            const std::vector<FaceBox>& input_boxes,
            std::vector<FaceBox>& out_boxes,
            std::vector<std::array<cv::Point2f, 5>>& out_landmarks) {
    out_boxes.clear();
    out_landmarks.clear();
    if (input_boxes.empty()) {
        return true;
    }

    std::vector<FaceBox> boxes = input_boxes;
    truncate_box_coords(boxes);

    std::vector<int> kept_indices;
    const std::vector<float> batch = build_batch_input(rgb_u8, boxes, 48, &kept_indices);
    if (kept_indices.empty()) {
        return true;
    }

    std::vector<FaceBox> kept_boxes;
    kept_boxes.reserve(kept_indices.size());
    for (int idx : kept_indices) {
        kept_boxes.push_back(boxes[idx]);
    }

    std::vector<Ort::Value> outputs;
    const std::vector<int64_t> input_shape{static_cast<int64_t>(kept_boxes.size()), 48, 48, 3};
    if (!run_onnx_session(onet, batch, input_shape, outputs) || outputs.size() != 3) {
        return false;
    }

    const float* reg = outputs[0].GetTensorData<float>();
    const float* points = outputs[1].GetTensorData<float>();
    const float* prob = outputs[2].GetTensorData<float>();

    std::vector<FaceBox> passed;
    std::vector<std::array<float, 4>> regs;
    std::vector<std::array<cv::Point2f, 5>> landmarks;
    for (size_t i = 0; i < kept_boxes.size(); ++i) {
        const float score = prob[i * 2 + 1];
        if (score <= kStageThresholds[2]) {
            continue;
        }
        FaceBox box = kept_boxes[i];
        box.score = score;
        passed.push_back(box);
        regs.push_back({{reg[i * 4 + 0], reg[i * 4 + 1], reg[i * 4 + 2], reg[i * 4 + 3]}});

        const float w = box.x2 - box.x1 + 1.f;
        const float h = box.y2 - box.y1 + 1.f;
        std::array<cv::Point2f, 5> lm{};
        for (int j = 0; j < 5; ++j) {
            lm[j].x = w * points[i * 10 + j] + box.x1 - 1.f;
            lm[j].y = h * points[i * 10 + 5 + j] + box.y1 - 1.f;
        }
        landmarks.push_back(lm);
    }

    if (passed.empty()) {
        return true;
    }

    bbreg(passed, regs);
    const std::vector<int> pick = nms(passed, 0.7f, true);
    out_boxes = apply_pick(passed, pick);
    out_landmarks = apply_pick_landmarks(landmarks, pick);
    return true;
}

cv::Rect to_rect(const FaceBox& box, const cv::Size& size) {
    const int x = std::max(0, static_cast<int>(std::floor(box.x1)));
    const int y = std::max(0, static_cast<int>(std::floor(box.y1)));
    const int x2 = std::min(size.width, static_cast<int>(std::ceil(box.x2)));
    const int y2 = std::min(size.height, static_cast<int>(std::ceil(box.y2)));
    return cv::Rect(x, y, std::max(0, x2 - x), std::max(0, y2 - y));
}

void draw_results(const cv::Mat& bgr_image,
                  const std::vector<MtcnnFaceResult>& results,
                  cv::Mat& vis) {
    vis = bgr_image.clone();
    for (const auto& face : results) {
        cv::rectangle(vis, face.bbox, cv::Scalar(255, 0, 255), 2);
        cv::putText(vis, cv::format("face %.2f", face.score),
                    cv::Point(face.bbox.x, std::max(18, face.bbox.y - 6)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 0, 255), 2);
        for (const auto& p : face.landmarks) {
            cv::circle(vis, p, 2, cv::Scalar(0, 255, 255), -1);
        }
    }
}

}  // namespace

bool infer_mtcnn_onnx(const std::string& model_hint,
                      const cv::Mat& bgr_image,
                      float conf_th,
                      std::vector<MtcnnFaceResult>& results,
                      float iou_threshold,
                      int min_face_size,
                      const std::string& save_path,
                      cv::Mat* vis_out) {
    results.clear();
    if (bgr_image.empty()) {
        std::cerr << "[mtcnn onnx] input image is empty" << std::endl;
        return false;
    }

    try {
        static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "mtcnn_onnx");
        static thread_local MtcnnSessionCache cache;
        if (!ensure_sessions(model_hint, cache, env)) {
            return false;
        }

        const auto t0 = std::chrono::steady_clock::now();
        const cv::Mat rgb_u8 = [&]() {
            cv::Mat rgb;
            cv::cvtColor(bgr_image, rgb, cv::COLOR_BGR2RGB);
            return rgb;
        }();

        std::vector<FaceBox> stage1_boxes = stage1(*cache.pnet, bgr_image, min_face_size);
        std::vector<FaceBox> stage2_boxes = stage2(*cache.rnet, rgb_u8, stage1_boxes);
        std::vector<FaceBox> final_boxes;
        std::vector<std::array<cv::Point2f, 5>> final_landmarks;
        if (!stage3(*cache.onet, rgb_u8, stage2_boxes, final_boxes, final_landmarks)) {
            std::cerr << "[mtcnn onnx] stage3 failed" << std::endl;
            return false;
        }

        std::vector<MtcnnFaceResult> raw_results;
        raw_results.reserve(final_boxes.size());
        for (size_t i = 0; i < final_boxes.size(); ++i) {
            if (final_boxes[i].score < conf_th) {
                continue;
            }
            MtcnnFaceResult face;
            face.bbox = to_rect(final_boxes[i], bgr_image.size());
            face.score = final_boxes[i].score;
            face.landmarks = final_landmarks[i];
            if (face.bbox.area() > 0) {
                raw_results.push_back(face);
            }
        }

        if (!raw_results.empty()) {
            std::vector<FaceBox> nms_boxes;
            nms_boxes.reserve(raw_results.size());
            for (const auto& item : raw_results) {
                FaceBox box;
                box.x1 = static_cast<float>(item.bbox.x);
                box.y1 = static_cast<float>(item.bbox.y);
                box.x2 = static_cast<float>(item.bbox.x + item.bbox.width);
                box.y2 = static_cast<float>(item.bbox.y + item.bbox.height);
                box.score = item.score;
                nms_boxes.push_back(box);
            }
            const float final_iou = std::clamp(iou_threshold, 0.05f, 0.95f);
            const std::vector<int> pick = nms(nms_boxes, final_iou, false);
            results.reserve(pick.size());
            for (int idx : pick) {
                results.push_back(raw_results[idx]);
            }
            std::sort(results.begin(), results.end(), [](const MtcnnFaceResult& a, const MtcnnFaceResult& b) {
                return a.score > b.score;
            });
        }

        const auto t1 = std::chrono::steady_clock::now();
        const double infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (vis_out || !save_path.empty()) {
            cv::Mat vis;
            draw_results(bgr_image, results, vis);
            if (vis_out) {
                *vis_out = vis;
            }
            if (!save_path.empty()) {
                cv::imwrite(save_path, vis);
            }
        }

        std::cout << "[mtcnn onnx] faces=" << results.size()
                  << " time=" << infer_ms << " ms"
                  << " min_face=" << min_face_size
                  << " root=" << cache.paths.root
                  << std::endl;
    } catch (const Ort::Exception& e) {
        std::cerr << "[mtcnn onnx] runtime error: " << e.what() << std::endl;
        return false;
    } catch (const std::exception& e) {
        std::cerr << "[mtcnn onnx] exception: " << e.what() << std::endl;
        return false;
    }

    return true;
}
