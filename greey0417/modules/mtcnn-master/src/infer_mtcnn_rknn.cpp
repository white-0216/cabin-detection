#include "infer_mtcnn_rknn.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "rknn_api.h"

namespace {

namespace fs = std::filesystem;

constexpr int kCanonicalInputW = 450;
constexpr int kCanonicalInputH = 344;
constexpr std::array<float, 3> kStageThresholds{{0.6f, 0.7f, 0.7f}};

struct PnetSpec {
    const char* filename;
    int width;
    int height;
    int out_w;
    int out_h;
    float scale;
};

constexpr std::array<PnetSpec, 9> kPnetSpecs{{
    {"PNet_270_207.rknn", 270, 207, 130, 99, 0.6f},
    {"PNet_192_147.rknn", 192, 147, 91, 69, 0.4254f},
    {"PNet_136_104.rknn", 136, 104, 63, 47, 0.3016086f},
    {"PNet_97_74.rknn", 97, 74, 44, 32, 0.2138405f},
    {"PNet_69_53.rknn", 69, 53, 30, 22, 0.15161291f},
    {"PNet_49_37.rknn", 49, 37, 20, 14, 0.10749356f},
    {"PNet_35_27.rknn", 35, 27, 13, 9, 0.07621293f},
    {"PNet_25_19.rknn", 25, 19, 8, 5, 0.05403497f},
    {"PNet_18_14.rknn", 18, 14, 4, 2, 0.03831079f},
}};

struct MtcnnRknnPaths {
    std::string root;
    std::array<std::string, kPnetSpecs.size()> pnet{};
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

struct StageCache {
    rknn_context ctx = 0;
    rknn_input_output_num io_num{};
    rknn_tensor_attr in_attr{};
    std::string model_path;

    ~StageCache() { reset(); }

    void reset() {
        if (ctx != 0) {
            rknn_destroy(ctx);
            ctx = 0;
        }
        io_num = rknn_input_output_num{};
        std::memset(&in_attr, 0, sizeof(in_attr));
        model_path.clear();
    }
};

struct MtcnnRknnCache {
    std::array<StageCache, kPnetSpecs.size()> pnet;
    StageCache rnet;
    StageCache onet;
    MtcnnRknnPaths paths;

    void reset() {
        for (auto& stage : pnet) stage.reset();
        rnet.reset();
        onet.reset();
        paths = MtcnnRknnPaths{};
    }
};

bool load_model(const std::string& path, std::vector<uint8_t>& data) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        std::cerr << "[mtcnn rknn] cannot open model file: " << path << std::endl;
        return false;
    }
    const std::streamsize size = f.tellg();
    f.seekg(0, std::ios::beg);
    data.resize(static_cast<size_t>(size));
    if (!f.read(reinterpret_cast<char*>(data.data()), size)) {
        std::cerr << "[mtcnn rknn] failed to read model file: " << path << std::endl;
        return false;
    }
    return true;
}

bool ensure_stage(StageCache& cache, const std::string& path, const char* tag) {
    if (cache.ctx != 0 && cache.model_path == path) {
        return true;
    }
    cache.reset();

    std::vector<uint8_t> model_data;
    if (!load_model(path, model_data)) {
        return false;
    }
    if (rknn_init(&cache.ctx, model_data.data(), static_cast<uint32_t>(model_data.size()), 0, nullptr) != RKNN_SUCC) {
        std::cerr << "[mtcnn rknn] " << tag << " rknn_init failed" << std::endl;
        cache.reset();
        return false;
    }
    if (rknn_query(cache.ctx, RKNN_QUERY_IN_OUT_NUM, &cache.io_num, sizeof(cache.io_num)) != RKNN_SUCC ||
        cache.io_num.n_input < 1) {
        std::cerr << "[mtcnn rknn] " << tag << " query in/out num failed" << std::endl;
        cache.reset();
        return false;
    }
    std::memset(&cache.in_attr, 0, sizeof(cache.in_attr));
    cache.in_attr.index = 0;
    if (rknn_query(cache.ctx, RKNN_QUERY_INPUT_ATTR, &cache.in_attr, sizeof(cache.in_attr)) != RKNN_SUCC) {
        std::cerr << "[mtcnn rknn] " << tag << " query input attr failed" << std::endl;
        cache.reset();
        return false;
    }

    cache.model_path = path;
    return true;
}

bool looks_like_mtcnn_rknn_source(const std::string& model_hint, MtcnnRknnPaths& out) {
    out = MtcnnRknnPaths{};
    if (model_hint.empty()) {
        return false;
    }

    std::error_code ec;
    std::set<std::string> seen;
    std::vector<fs::path> candidates;
    auto add_path_and_ancestors = [&](fs::path p) {
        for (int depth = 0; depth < 3 && !p.empty(); ++depth) {
            const std::string key = p.lexically_normal().string();
            if (!key.empty() && seen.insert(key).second) {
                candidates.push_back(p);
            }
            p = p.parent_path();
        }
    };

    const fs::path hint(model_hint);
    if (fs::is_directory(hint, ec)) {
        add_path_and_ancestors(hint);
        add_path_and_ancestors(hint / "mtcnn_ort");
        add_path_and_ancestors(hint / "mtcnn-onnxruntime-main" / "mtcnn_ort");
    } else {
        add_path_and_ancestors(hint.parent_path());
    }

    for (const auto& dir : candidates) {
        if (dir.empty()) {
            continue;
        }
        bool ok = fs::exists(dir / "RNet.rknn", ec) && fs::exists(dir / "ONet.rknn", ec);
        for (const auto& spec : kPnetSpecs) {
            ok = ok && fs::exists(dir / spec.filename, ec);
        }
        if (!ok) {
            continue;
        }
        out.root = dir.string();
        out.rnet = (dir / "RNet.rknn").string();
        out.onet = (dir / "ONet.rknn").string();
        for (size_t i = 0; i < kPnetSpecs.size(); ++i) {
            out.pnet[i] = (dir / kPnetSpecs[i].filename).string();
        }
        return true;
    }
    return false;
}

bool ensure_cache(const std::string& model_hint, MtcnnRknnCache& cache) {
    MtcnnRknnPaths resolved;
    if (!looks_like_mtcnn_rknn_source(model_hint, resolved)) {
        std::cerr << "[mtcnn rknn] failed to resolve PNet/RNet/ONet from: " << model_hint << std::endl;
        return false;
    }
    if (!cache.paths.root.empty() && cache.paths.root == resolved.root) {
        bool ready = true;
        for (size_t i = 0; i < kPnetSpecs.size(); ++i) {
            ready = ready && cache.pnet[i].ctx != 0;
        }
        ready = ready && cache.rnet.ctx != 0 && cache.onet.ctx != 0;
        if (ready) {
            return true;
        }
    }

    cache.reset();
    for (size_t i = 0; i < kPnetSpecs.size(); ++i) {
        const std::string tag = std::string("pnet[") + std::to_string(i) + "]";
        if (!ensure_stage(cache.pnet[i], resolved.pnet[i], tag.c_str())) {
            cache.reset();
            return false;
        }
    }
    if (!ensure_stage(cache.rnet, resolved.rnet, "rnet") ||
        !ensure_stage(cache.onet, resolved.onet, "onet")) {
        cache.reset();
        return false;
    }
    cache.paths = resolved;
    std::cout << "[mtcnn rknn] contexts loaded from " << cache.paths.root << std::endl;
    return true;
}

std::vector<uint8_t> hwc_to_cwh_u8(const cv::Mat& rgb) {
    cv::Mat src = rgb;
    if (!src.isContinuous()) {
        src = src.clone();
    }
    const int h = src.rows;
    const int w = src.cols;
    std::vector<uint8_t> out(static_cast<size_t>(3) * static_cast<size_t>(w) * static_cast<size_t>(h));
    size_t idx = 0;
    for (int c = 0; c < 3; ++c) {
        for (int x = 0; x < w; ++x) {
            for (int y = 0; y < h; ++y) {
                out[idx++] = src.ptr<cv::Vec3b>(y)[x][c];
            }
        }
    }
    return out;
}

std::vector<float> convert_u8_to_f32(const std::vector<uint8_t>& input_u8) {
    std::vector<float> out(input_u8.size());
    for (size_t i = 0; i < input_u8.size(); ++i) {
        out[i] = static_cast<float>(input_u8[i]);
    }
    return out;
}

bool run_stage(StageCache& cache,
               const std::vector<uint8_t>& input_u8,
               std::vector<rknn_output>& outputs) {
    if (cache.ctx == 0) {
        return false;
    }

    std::vector<float> input_f32;
    rknn_input input{};
    input.index = 0;
    input.fmt = RKNN_TENSOR_NCHW;
    if (cache.in_attr.type == RKNN_TENSOR_UINT8 || cache.in_attr.type == RKNN_TENSOR_INT8) {
        input.type = RKNN_TENSOR_UINT8;
        input.size = static_cast<uint32_t>(input_u8.size());
        input.buf = const_cast<uint8_t*>(input_u8.data());
    } else {
        input_f32 = convert_u8_to_f32(input_u8);
        input.type = RKNN_TENSOR_FLOAT32;
        input.size = static_cast<uint32_t>(input_f32.size() * sizeof(float));
        input.buf = input_f32.data();
    }

    if (rknn_inputs_set(cache.ctx, 1, &input) != RKNN_SUCC) {
        std::cerr << "[mtcnn rknn] rknn_inputs_set failed for " << cache.model_path << std::endl;
        cache.reset();
        return false;
    }
    if (rknn_run(cache.ctx, nullptr) != RKNN_SUCC) {
        std::cerr << "[mtcnn rknn] rknn_run failed for " << cache.model_path << std::endl;
        cache.reset();
        return false;
    }

    outputs.assign(static_cast<size_t>(cache.io_num.n_output), rknn_output{});
    for (auto& out : outputs) {
        out.want_float = 1;
        out.is_prealloc = 0;
    }
    if (rknn_outputs_get(cache.ctx, cache.io_num.n_output, outputs.data(), nullptr) != RKNN_SUCC) {
        std::cerr << "[mtcnn rknn] rknn_outputs_get failed for " << cache.model_path << std::endl;
        cache.reset();
        outputs.clear();
        return false;
    }
    return true;
}

void release_outputs(StageCache& cache, std::vector<rknn_output>& outputs) {
    if (cache.ctx != 0 && !outputs.empty()) {
        rknn_outputs_release(cache.ctx, cache.io_num.n_output, outputs.data());
    }
    outputs.clear();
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

bool extract_padded_patch_rgb(const cv::Mat& rgb,
                              const FaceBox& box,
                              int target_size,
                              cv::Mat& out_patch) {
    const int w = rgb.cols;
    const int h = rgb.rows;
    int x = static_cast<int>(box.x1);
    int y = static_cast<int>(box.y1);
    int ex = static_cast<int>(box.x2);
    int ey = static_cast<int>(box.y2);
    const int tmpw = ex - x + 1;
    const int tmph = ey - y + 1;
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
    cv::resize(tmp, out_patch, cv::Size(target_size, target_size), 0, 0, cv::INTER_LINEAR);
    return true;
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

std::vector<FaceBox> stage1(MtcnnRknnCache& cache,
                            const cv::Mat& rgb_u8,
                            int min_face_size) {
    static bool warned_min_face = false;
    if (min_face_size != 20 && !warned_min_face) {
        std::cout << "[mtcnn rknn] fixed PNet pyramid expects min_face=20; using 20 instead of "
                  << min_face_size << std::endl;
        warned_min_face = true;
    }
    (void)min_face_size;

    std::vector<FaceBox> total_boxes;
    for (size_t i = 0; i < kPnetSpecs.size(); ++i) {
        const auto& spec = kPnetSpecs[i];
        cv::Mat resized;
        cv::resize(rgb_u8, resized, cv::Size(spec.width, spec.height), 0, 0, cv::INTER_LINEAR);
        const std::vector<uint8_t> input = hwc_to_cwh_u8(resized);

        std::vector<rknn_output> outputs;
        if (!run_stage(cache.pnet[i], input, outputs) || outputs.size() != 2) {
            release_outputs(cache.pnet[i], outputs);
            continue;
        }

        const float* reg = static_cast<const float*>(outputs[0].buf);
        const float* prob = static_cast<const float*>(outputs[1].buf);
        const size_t plane = static_cast<size_t>(spec.out_w) * static_cast<size_t>(spec.out_h);
        std::vector<FaceBox> boxes;
        boxes.reserve(plane / 4 + 1);
        for (int y = 0; y < spec.out_h; ++y) {
            for (int x = 0; x < spec.out_w; ++x) {
                const size_t pos = static_cast<size_t>(x) * static_cast<size_t>(spec.out_h) + static_cast<size_t>(y);
                const float score = prob[plane + pos];
                if (score < kStageThresholds[0]) {
                    continue;
                }
                FaceBox box;
                box.x1 = std::trunc((2.f * x + 1.f) / spec.scale);
                box.y1 = std::trunc((2.f * y + 1.f) / spec.scale);
                box.x2 = std::trunc((2.f * x + 12.f) / spec.scale);
                box.y2 = std::trunc((2.f * y + 12.f) / spec.scale);
                box.score = score;
                box.reg = {{reg[pos], reg[plane + pos], reg[plane * 2 + pos], reg[plane * 3 + pos]}};
                boxes.push_back(box);
            }
        }
        release_outputs(cache.pnet[i], outputs);

        if (!boxes.empty()) {
            const std::vector<int> pick = nms(boxes, 0.5f, false);
            const std::vector<FaceBox> picked = apply_pick(boxes, pick);
            total_boxes.insert(total_boxes.end(), picked.begin(), picked.end());
        }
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

std::vector<FaceBox> stage2(MtcnnRknnCache& cache,
                            const cv::Mat& rgb_u8,
                            const std::vector<FaceBox>& input_boxes) {
    if (input_boxes.empty()) {
        return {};
    }

    std::vector<FaceBox> passed;
    std::vector<std::array<float, 4>> regs;
    passed.reserve(input_boxes.size());
    regs.reserve(input_boxes.size());

    for (const auto& input_box : input_boxes) {
        cv::Mat patch;
        if (!extract_padded_patch_rgb(rgb_u8, input_box, 24, patch)) {
            continue;
        }
        const std::vector<uint8_t> input = hwc_to_cwh_u8(patch);
        std::vector<rknn_output> outputs;
        if (!run_stage(cache.rnet, input, outputs) || outputs.size() != 2) {
            release_outputs(cache.rnet, outputs);
            continue;
        }
        const float* reg = static_cast<const float*>(outputs[0].buf);
        const float* prob = static_cast<const float*>(outputs[1].buf);
        const float score = prob[1];
        if (score > kStageThresholds[1]) {
            FaceBox box = input_box;
            box.score = score;
            passed.push_back(box);
            regs.push_back({{reg[0], reg[1], reg[2], reg[3]}});
        }
        release_outputs(cache.rnet, outputs);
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

bool stage3(MtcnnRknnCache& cache,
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

    std::vector<FaceBox> passed;
    std::vector<std::array<float, 4>> regs;
    std::vector<std::array<cv::Point2f, 5>> landmarks;
    passed.reserve(boxes.size());
    regs.reserve(boxes.size());
    landmarks.reserve(boxes.size());

    for (const auto& input_box : boxes) {
        cv::Mat patch;
        if (!extract_padded_patch_rgb(rgb_u8, input_box, 48, patch)) {
            continue;
        }
        const std::vector<uint8_t> input = hwc_to_cwh_u8(patch);
        std::vector<rknn_output> outputs;
        if (!run_stage(cache.onet, input, outputs) || outputs.size() != 3) {
            release_outputs(cache.onet, outputs);
            continue;
        }
        const float* reg = static_cast<const float*>(outputs[0].buf);
        const float* points = static_cast<const float*>(outputs[1].buf);
        const float* prob = static_cast<const float*>(outputs[2].buf);
        const float score = prob[1];
        if (score > kStageThresholds[2]) {
            FaceBox box = input_box;
            box.score = score;
            passed.push_back(box);
            regs.push_back({{reg[0], reg[1], reg[2], reg[3]}});

            const float w = box.x2 - box.x1 + 1.f;
            const float h = box.y2 - box.y1 + 1.f;
            std::array<cv::Point2f, 5> lm{};
            for (int j = 0; j < 5; ++j) {
                lm[j].x = w * points[j] + box.x1 - 1.f;
                lm[j].y = h * points[5 + j] + box.y1 - 1.f;
            }
            landmarks.push_back(lm);
        }
        release_outputs(cache.onet, outputs);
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

cv::Rect to_rect_scaled(const FaceBox& box, const cv::Size& src_size, const cv::Size& dst_size) {
    const float sx = static_cast<float>(dst_size.width) / static_cast<float>(src_size.width);
    const float sy = static_cast<float>(dst_size.height) / static_cast<float>(src_size.height);
    const int x = std::max(0, static_cast<int>(std::floor(box.x1 * sx)));
    const int y = std::max(0, static_cast<int>(std::floor(box.y1 * sy)));
    const int x2 = std::min(dst_size.width, static_cast<int>(std::ceil(box.x2 * sx)));
    const int y2 = std::min(dst_size.height, static_cast<int>(std::ceil(box.y2 * sy)));
    return cv::Rect(x, y, std::max(0, x2 - x), std::max(0, y2 - y));
}

std::array<cv::Point2f, 5> scale_landmarks(const std::array<cv::Point2f, 5>& src,
                                           const cv::Size& src_size,
                                           const cv::Size& dst_size) {
    const float sx = static_cast<float>(dst_size.width) / static_cast<float>(src_size.width);
    const float sy = static_cast<float>(dst_size.height) / static_cast<float>(src_size.height);
    std::array<cv::Point2f, 5> dst{};
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i].x = src[i].x * sx;
        dst[i].y = src[i].y * sy;
    }
    return dst;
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

bool infer_mtcnn_rknn(const std::string& model_hint,
                      const cv::Mat& bgr_image,
                      float conf_th,
                      std::vector<MtcnnFaceResult>& results,
                      const char* target,
                      float iou_threshold,
                      int min_face_size,
                      const std::string& save_path,
                      cv::Mat* vis_out) {
    (void)target;
    results.clear();
    if (bgr_image.empty()) {
        std::cerr << "[mtcnn rknn] input image is empty" << std::endl;
        return false;
    }

    try {
        static thread_local MtcnnRknnCache cache;
        if (!ensure_cache(model_hint, cache)) {
            return false;
        }

        const auto t0 = std::chrono::steady_clock::now();
        cv::Mat canonical_bgr;
        cv::resize(bgr_image, canonical_bgr, cv::Size(kCanonicalInputW, kCanonicalInputH), 0, 0, cv::INTER_LINEAR);
        cv::Mat canonical_rgb;
        cv::cvtColor(canonical_bgr, canonical_rgb, cv::COLOR_BGR2RGB);

        std::vector<FaceBox> stage1_boxes = stage1(cache, canonical_rgb, min_face_size);
        std::vector<FaceBox> stage2_boxes = stage2(cache, canonical_rgb, stage1_boxes);
        std::vector<FaceBox> final_boxes;
        std::vector<std::array<cv::Point2f, 5>> final_landmarks;
        if (!stage3(cache, canonical_rgb, stage2_boxes, final_boxes, final_landmarks)) {
            std::cerr << "[mtcnn rknn] stage3 failed" << std::endl;
            return false;
        }

        std::vector<MtcnnFaceResult> raw_results;
        raw_results.reserve(final_boxes.size());
        for (size_t i = 0; i < final_boxes.size(); ++i) {
            if (final_boxes[i].score < conf_th) {
                continue;
            }
            MtcnnFaceResult face;
            face.bbox = to_rect_scaled(final_boxes[i], cv::Size(kCanonicalInputW, kCanonicalInputH), bgr_image.size());
            face.score = final_boxes[i].score;
            face.landmarks = scale_landmarks(final_landmarks[i], cv::Size(kCanonicalInputW, kCanonicalInputH), bgr_image.size());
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

        std::cout << "[mtcnn rknn] faces=" << results.size()
                  << " time=" << infer_ms << " ms"
                  << " min_face=" << 20
                  << " root=" << cache.paths.root
                  << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "[mtcnn rknn] exception: " << e.what() << std::endl;
        return false;
    }

    return true;
}
