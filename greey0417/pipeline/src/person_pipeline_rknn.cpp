#include "person_pipeline.h"

#include <fstream>
#include <iostream>
#include <chrono>
#include <limits>
#include <cmath>
#include <cctype>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <sstream>

#include "dms_log.h"

#include "config_env.h"
#include "seat_filter.h"
#include "face_align.h"
#include "behavior_eval.h"
#include "metric_smooth.h"
#include "height_estimate.h"

#include "infer_ultraface_rknn.h"
#include "infer_mtcnn_rknn.h"
#include "infer_fastestdet_rknn.h"
#include "infer_age_gender_rknn.h"
#include "infer_mobilenetv3_rknn.h"
#include "infer_lite_mono_rknn.h"
#include "mono_calib.h"
#include "rtmpose_rknn.h"
#include "pose_angle.h"
// DMS_RKNN_DISABLE_FACE_WORKER=1 \
// DMS_RKNN_DISABLE_FRONT_PARALLEL=1 \
// DMS_RKNN_DISABLE_MONO_PARALLEL=1 \
// LITE_MONO_RKNN_CORE_MASK=0 \
// RTMPOSE_RKNN_CORE_MASK=1 \
// DMS_RKNN_WAIT_TIMEOUT_MS=5000 \
// ./build_rknn/pipeline/person_pipeline_app \
//   models/FastestDet/babyseat-AP05:0.6751-352*352.rknn \
//   models/mobilenetv3/belt/mobilenetv3_large_model_exclude_belt2_leftheyellow.rknn \
//   models/rtmpose/rtmpose-s/rtmpose-m-fp32test.rknn \
//   --ir-dir /home/kickpi/dms-mp4-belt-pose/data/0205夜晚/ir \
//   --det-labels modules/FastestDet/label.txt \
//   --belt-labels modules/mobilenetv3/label.txt \
//   --babyseat-dir-model models/mobilenetv3/babyseat-direction/best_mobilenetv3_small_model_babyseat_2class.rknn \
//   --babyseat-dir-labels models/mobilenetv3/babyseat-direction/2_classes.txt \
//   --age-model models/age-gender-split/best_mobilenetv3_small_age_only_raw_4source_8_2_c2_40000_ordinal_gray3_ordinal.rknn \
//   --gender-model models/age-gender-split/mobilenetv3_small_100_0324_gender_split_dataset_gray_3source_0325_random.rknn \
//   --age-labels 0-6,8-16,18-100 \
//   --gender-labels female,male \
//   --mono-model modules/lite-mono/example/split_models/weights19_old/weights19_old_no_xca_encoder.rknn \
//   --mono-depth-model modules/lite-mono/example/split_models/weights19_old/weights19_old_no_xca_depth.rknn \
//   --face-model models/Face-Detector-1MB-master/version-slim-320_simplified.rknn

PersonPipeline::PersonPipeline(const Config& cfg) : cfg_(cfg) {
    // Start persistent mono worker thread (keeps RKNN context alive across frames)
    mono_worker_ = std::thread(&PersonPipeline::mono_worker_loop, this);
    for (size_t i = 0; i < seat_workers_.size(); ++i) {
        seat_workers_[i].thread = std::thread(&PersonPipeline::seat_worker_loop, this, i);
        seat_face_workers_[i].thread = std::thread(&PersonPipeline::seat_face_worker_loop, this, i);
    }
}

PersonPipeline::~PersonPipeline() {
    {
        std::lock_guard<std::mutex> lk(mono_mu_);
        mono_shutdown_ = true;
    }
    mono_cv_ready_.notify_one();
    if (mono_worker_.joinable()) mono_worker_.join();

    for (auto& worker : seat_workers_) {
        {
            std::lock_guard<std::mutex> lk(worker.mu);
            worker.shutdown = true;
        }
        worker.cv_ready.notify_one();
    }
    for (auto& worker : seat_workers_) {
        if (worker.thread.joinable()) worker.thread.join();
    }
    for (auto& worker : seat_face_workers_) {
        {
            std::lock_guard<std::mutex> lk(worker.mu);
            worker.shutdown = true;
        }
        worker.cv_ready.notify_one();
    }
    for (auto& worker : seat_face_workers_) {
        if (worker.thread.joinable()) worker.thread.join();
    }
}

void PersonPipeline::mono_worker_loop() {
    for (;;) {
        std::unique_lock<std::mutex> lk(mono_mu_);
        mono_debug_stage_ = "waiting_task";
        mono_cv_ready_.wait(lk, [this] { return mono_has_task_ || mono_shutdown_; });
        if (mono_shutdown_) {
            mono_debug_stage_ = "shutdown";
            return;
        }
        auto func = std::move(mono_task_.func);
        mono_has_task_ = false;
        mono_debug_stage_ = "running_task";
        lk.unlock();

        func();

        lk.lock();
        mono_done_ = true;
        mono_debug_stage_ = "done";
        lk.unlock();
        mono_cv_done_.notify_one();
    }
}

void PersonPipeline::seat_worker_loop(size_t idx) {
    auto& worker = seat_workers_[idx];
    for (;;) {
        std::unique_lock<std::mutex> lk(worker.mu);
        worker.debug_stage = "waiting_task";
        worker.cv_ready.wait(lk, [&worker] { return worker.has_task || worker.shutdown; });
        if (worker.shutdown) {
            worker.debug_stage = "shutdown";
            return;
        }
        auto func = std::move(worker.task.func);
        worker.has_task = false;
        worker.debug_stage = "running_task";
        lk.unlock();

        func();

        lk.lock();
        worker.done = true;
        worker.debug_stage = "done";
        lk.unlock();
        worker.cv_done.notify_one();
    }
}

void PersonPipeline::seat_face_worker_loop(size_t idx) {
    auto& worker = seat_face_workers_[idx];
    for (;;) {
        std::unique_lock<std::mutex> lk(worker.mu);
        worker.debug_stage = "waiting_task";
        worker.cv_ready.wait(lk, [&worker] { return worker.has_task || worker.shutdown; });
        if (worker.shutdown) {
            worker.debug_stage = "shutdown";
            return;
        }
        auto func = std::move(worker.task.func);
        worker.has_task = false;
        worker.debug_stage = "running_task";
        lk.unlock();

        func();

        lk.lock();
        worker.done = true;
        worker.debug_stage = "done";
        lk.unlock();
        worker.cv_done.notify_one();
    }
}

static std::vector<std::string> load_labels(const std::string& path) {
    std::vector<std::string> names;
    if (path.empty()) return names;
    std::ifstream f(path);
    if (f.is_open()) {
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (!line.empty()) names.push_back(line);
        }
        return names;
    }

    std::stringstream ss(path);
    std::string token;
    while (std::getline(ss, token, ',')) {
        token.erase(token.begin(), std::find_if(token.begin(), token.end(), [](unsigned char ch) {
            return !std::isspace(ch);
        }));
        token.erase(std::find_if(token.rbegin(), token.rend(), [](unsigned char ch) {
            return !std::isspace(ch);
        }).base(), token.end());
        if (!token.empty()) {
            names.push_back(token);
        }
    }
    return names;
}

static std::string normalize_label_key(const std::string& label) {
    std::string key;
    key.reserve(label.size());
    for (unsigned char ch : label) {
        if (std::isalnum(ch)) {
            key.push_back(static_cast<char>(std::tolower(ch)));
        }
    }
    return key;
}

static std::string compact_json(std::string s) {
    s.erase(std::remove_if(s.begin(), s.end(),
                           [](unsigned char c) { return std::isspace(c) != 0; }),
            s.end());
    return s;
}

static bool detect_pose_imagenet_norm(const std::string& model_path, bool& use_imagenet) {
    namespace fs = std::filesystem;
    fs::path p(model_path);
    fs::path pipeline_json = p.parent_path() / "pipeline.json";
    if (!fs::exists(pipeline_json)) return false;

    std::ifstream f(pipeline_json);
    if (!f) return false;
    std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::string s = compact_json(raw);

    const bool has_imagenet = (s.find("123.675") != std::string::npos) &&
                              (s.find("116.28") != std::string::npos) &&
                              (s.find("103.53") != std::string::npos) &&
                              (s.find("58.395") != std::string::npos);
    const bool raw_u8 = (s.find("\"to_float\":false") != std::string::npos) &&
                        (s.find("\"mean\":[0,0,0]") != std::string::npos) &&
                        (s.find("\"std\":[1,1,1]") != std::string::npos);
    if (has_imagenet) {
        use_imagenet = true;
        return true;
    }
    if (raw_u8) {
        use_imagenet = false;
        return true;
    }
    return false;
}

static int infer_person_class_from_labels(const std::vector<std::string>& labels) {
    static const std::array<const char*, 6> kAliases = {
        "person", "passenger", "occupant", "pedestrian", "human", "people"
    };
    for (const char* alias : kAliases) {
        for (size_t i = 0; i < labels.size(); ++i) {
            if (normalize_label_key(labels[i]) == alias) {
                return static_cast<int>(i);
            }
        }
    }
    return -1;
}

template <size_t N>
static int infer_class_from_aliases(const std::vector<std::string>& labels,
                                    const std::array<const char*, N>& aliases) {
    for (const char* alias : aliases) {
        for (size_t i = 0; i < labels.size(); ++i) {
            if (normalize_label_key(labels[i]) == alias) {
                return static_cast<int>(i);
            }
        }
    }
    return -1;
}

static std::string person_class_label(const std::vector<std::string>& labels, int cls_id) {
    if (cls_id >= 0 && cls_id < static_cast<int>(labels.size())) {
        return labels[static_cast<size_t>(cls_id)];
    }
    return std::to_string(cls_id);
}

static void resolve_det_person_class(PersonPipeline::Config& cfg,
                                     const std::vector<std::string>& det_labels,
                                     const char* log_tag) {
    if (cfg.det_person_cls >= 0) {
        DMS_LOG_INFO(log_tag
                  << " person class id explicitly set: " << cfg.det_person_cls
                  << " label=" << person_class_label(det_labels, cfg.det_person_cls));
        return;
    }

    int inferred = infer_person_class_from_labels(det_labels);
    if (inferred >= 0) {
        cfg.det_person_cls = inferred;
        DMS_LOG_INFO(log_tag
                  << " person class id inferred: " << cfg.det_person_cls
                  << " label=" << person_class_label(det_labels, cfg.det_person_cls));
    } else {
        DMS_LOG_INFO(log_tag
                  << " no person label match in det labels; accepting all classes");
        if (!det_labels.empty()) {
            DMS_LOG_WARN(log_tag << " warning=no_person_label_match");
        }
    }
}

// ─── RKNN-specific helpers (not in extracted modules) ───────────────────────

static cv::Mat to_gray_u8(const cv::Mat& src) {
    cv::Mat gray;
    if (src.empty()) return gray;
    if (src.channels() == 1) {
        gray = src;
    } else {
        cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    }
    if (gray.type() == CV_8UC1) {
        return gray;
    }
    cv::Mat gray_f;
    gray.convertTo(gray_f, CV_32F);
    cv::Mat flat = gray_f.reshape(1, 1);
    cv::Mat sorted;
    cv::sort(flat, sorted, cv::SORT_ASCENDING);
    const int total = sorted.cols;
    if (total <= 0) return cv::Mat();
    int idx_lo = static_cast<int>(0.02 * total);
    int idx_hi = static_cast<int>(0.98 * total);
    idx_lo = std::clamp(idx_lo, 0, total - 1);
    idx_hi = std::clamp(idx_hi, 0, total - 1);
    const float lo = sorted.at<float>(0, idx_lo);
    const float hi = sorted.at<float>(0, idx_hi);
    cv::Mat gray_u8;
    if (hi > lo + 1e-6f) {
        cv::Mat gray_norm;
        gray_norm = (gray_f - lo) / (hi - lo);
        cv::min(gray_norm, 1.0, gray_norm);
        cv::max(gray_norm, 0.0, gray_norm);
        gray_norm.convertTo(gray_u8, CV_8U, 255.0);
    } else {
        gray_u8 = cv::Mat::zeros(gray.size(), CV_8U);
    }
    return gray_u8;
}

struct FramePreprocessed {
    cv::Mat bgr;
    cv::Mat bgr_gray;
    cv::Mat ir_gray_u8;
    cv::Mat mono_ir;
    cv::Mat mono_ir_norm;
    double mono_preprocess_ms{0.0};
};

static bool prepare_frame_preprocessed(const cv::Mat& bgr,
                                       const cv::Mat& ir_raw,
                                       const cv::Size& mono_input_size,
                                       bool need_mono_input,
                                       FramePreprocessed& out) {
    if (bgr.empty()) return false;

    out = FramePreprocessed{};
    out.bgr = bgr;
    cv::cvtColor(out.bgr, out.bgr_gray, cv::COLOR_BGR2GRAY);

    out.ir_gray_u8 = to_gray_u8(ir_raw);
    if (out.ir_gray_u8.empty()) {
        out.ir_gray_u8 = out.bgr_gray;
    } else if (out.ir_gray_u8.size() != out.bgr.size()) {
        cv::resize(out.ir_gray_u8, out.ir_gray_u8, out.bgr.size(), 0, 0, cv::INTER_LINEAR);
    }

    out.mono_ir = ir_raw.empty() ? out.ir_gray_u8 : ir_raw;
    if (!out.mono_ir.empty() && out.mono_ir.size() != out.bgr.size()) {
        cv::resize(out.mono_ir, out.mono_ir, out.bgr.size(), 0, 0, cv::INTER_LINEAR);
    }

    if (need_mono_input && !out.mono_ir.empty()) {
        auto t0 = std::chrono::steady_clock::now();
        if (preprocess_lite_mono_rknn_input(out.mono_ir, mono_input_size, out.mono_ir_norm)) {
            auto t1 = std::chrono::steady_clock::now();
            out.mono_preprocess_ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();
        } else {
            out.mono_ir_norm.release();
            out.mono_preprocess_ms = 0.0;
            DMS_LOG_WARN("[pipeline] lite-mono frame preprocess failed, fallback to internal preprocess");
        }
    }
    return true;
}

static bool get_upper_body_rect(const std::vector<cv::Point2f>& kps,
                                const cv::Size& image_size,
                                cv::Rect& out,
                                int pad = 20) {
    const int shoulder_indices[2] = {5, 6};
    const int hip_indices[2] = {11, 12};
    std::vector<cv::Point2f> shoulders;
    std::vector<cv::Point2f> hips;
    auto push_if_valid = [&](int idx, std::vector<cv::Point2f>& dst) {
        if (idx < 0 || idx >= static_cast<int>(kps.size())) return;
        const auto& p = kps[idx];
        if (std::isfinite(p.x) && std::isfinite(p.y)) dst.push_back(p);
    };
    for (int idx : shoulder_indices) push_if_valid(idx, shoulders);
    for (int idx : hip_indices) push_if_valid(idx, hips);
    if (shoulders.size() < 2 || hips.size() < 2) return false;

    float min_x = std::numeric_limits<float>::max();
    float min_y = std::numeric_limits<float>::max();
    float max_x = std::numeric_limits<float>::lowest();
    float max_y = std::numeric_limits<float>::lowest();
    for (const auto& p : shoulders) {
        min_x = std::min(min_x, p.x); min_y = std::min(min_y, p.y);
        max_x = std::max(max_x, p.x); max_y = std::max(max_y, p.y);
    }
    for (const auto& p : hips) {
        min_x = std::min(min_x, p.x); min_y = std::min(min_y, p.y);
        max_x = std::max(max_x, p.x); max_y = std::max(max_y, p.y);
    }

    int x1 = std::max(0, static_cast<int>(std::floor(min_x)) - pad);
    int y1 = std::max(0, static_cast<int>(std::floor(min_y)) - pad);
    int x2 = std::min(image_size.width, static_cast<int>(std::ceil(max_x)) + pad);
    int y2 = std::min(image_size.height, static_cast<int>(std::ceil(max_y)) + pad);
    if (x2 <= x1 || y2 <= y1) return false;
    out = cv::Rect(x1, y1, x2 - x1, y2 - y1);
    return true;
}

static bool is_reasonable_upper_body_rect(const cv::Rect& upper_body, const cv::Rect& det_box) {
    if (upper_body.area() <= 0 || det_box.area() <= 0) return false;
    if (upper_body.width < 24 || upper_body.height < 24) return false;
    const float area_ratio = static_cast<float>(upper_body.area()) / static_cast<float>(det_box.area());
    if (area_ratio < 0.20f || area_ratio > 1.20f) return false;
    cv::Rect inter = upper_body & det_box;
    if (inter.area() <= 0) return false;
    float inter_ratio = static_cast<float>(inter.area()) / static_cast<float>(upper_body.area());
    return inter_ratio >= 0.30f;
}

// ─── load() ─────────────────────────────────────────────────────────────────

bool PersonPipeline::load() {
    det_labels_ = load_labels(cfg_.det_labels);
    belt_labels_ = load_labels(cfg_.belt_labels);
    babyseat_dir_labels_ = load_labels(cfg_.babyseat_dir_labels);
    age_labels_ = load_labels(cfg_.age_labels);
    gender_labels_ = load_labels(cfg_.gender_labels);
    resolve_det_person_class(cfg_, det_labels_, "[det filter rknn]");
    cfg_.cls_crop_expand_ratio = std::clamp(cfg_.cls_crop_expand_ratio, 0.f, 1.f);
    cfg_.age_gender_crop_expand_ratio = std::clamp(cfg_.age_gender_crop_expand_ratio, 0.f, 1.f);
    cfg_.age_score_threshold = std::clamp(cfg_.age_score_threshold, 0.f, 1.f);
    cfg_.gender_score_threshold = std::clamp(cfg_.gender_score_threshold, 0.f, 1.f);
    DMS_LOG_INFO("[cls rknn] crop_expand_ratio=" << cfg_.cls_crop_expand_ratio
              << " age_gender_crop_expand_ratio=" << cfg_.age_gender_crop_expand_ratio
              << " age_thr=" << cfg_.age_score_threshold
              << " gender_thr=" << cfg_.gender_score_threshold
              << " babyseat_dir=" << (!cfg_.babyseat_dir_onnx.empty() ? "1" : "0")
              << " age_gender=" << ((!cfg_.age_onnx.empty()) ? "1" : "0"));

    det_loaded_ = !cfg_.det_onnx.empty();
    belt_loaded_ = !cfg_.belt_onnx.empty();
    babyseat_dir_loaded_ = !cfg_.babyseat_dir_onnx.empty();
    if (cfg_.age_onnx.empty() && !cfg_.gender_onnx.empty()) {
        DMS_LOG_WARN("[cls rknn] --gender-model without --age-model; gender disabled");
    }
    age_gender_loaded_ = !cfg_.age_onnx.empty();
    pose_loaded_ = !cfg_.pose_onnx.empty();

    // Load pipeline configs once (P2三: 配置管理统一)
    behavior_cfg_base_ = load_behavior_onnx_config();
    seat_filter_cfg_   = load_seat_filter_config();
    height_cfg_        = load_height_onnx_config();
    bodytype_model_    = load_bodytype_model(cfg_.bodytype_model_path);
    metric_cfg_        = load_metric_smooth_config();

    DMS_LOG_INFO("[behavior rknn] enable=" << (behavior_cfg_base_.enable ? "1" : "0")
              << " foot_thr=" << behavior_cfg_base_.foot_score_threshold
              << " head_thr=" << behavior_cfg_base_.head_score_threshold
              << " confirm=" << behavior_cfg_base_.confirm_frames
              << " recover=" << behavior_cfg_base_.recover_frames
              << " use_roi=" << (behavior_cfg_base_.use_dashboard_roi ? "1" : "0"));
    DMS_LOG_INFO("[seat filter rknn] front_row_min_area_ratio=" << seat_filter_cfg_.front_row_min_area_ratio
              << " split_x=" << seat_filter_cfg_.left_right_split_x_norm
              << " rear_bbox_only=" << (seat_filter_cfg_.rear_bbox_only ? "1" : "0")
              << " behavior_only_copilot=" << (seat_filter_cfg_.behavior_only_copilot ? "1" : "0")
              << " front_keep_largest=" << (seat_filter_cfg_.front_keep_largest_only ? "1" : "0")
              << " front_left_roi=" << (seat_filter_cfg_.use_front_left_roi ? "1" : "0")
              << " front_right_roi=" << (seat_filter_cfg_.use_front_right_roi ? "1" : "0"));
    DMS_LOG_INFO("[height rknn] enable=" << (height_cfg_.enable ? "1" : "0")
              << " min_valid_edges=" << height_cfg_.min_valid_edges
              << " min_feature_count=" << height_cfg_.min_feature_count
              << " assume_sit=" << (height_cfg_.assume_sit ? "1" : "0")
              << " min_mm=" << height_cfg_.min_height_mm
              << " max_mm=" << height_cfg_.max_height_mm);
    DMS_LOG_INFO("[bodytype rknn] model=" << (cfg_.bodytype_model_path.empty() ? "none" : cfg_.bodytype_model_path)
              << " loaded=" << (bodytype_model_.loaded ? "1" : "0")
              << " labels=" << bodytype_model_.labels.size()
              << " min_features=" << bodytype_model_.min_valid_features);
    DMS_LOG_INFO("[metric smooth rknn] enable=" << (metric_cfg_.enable ? "1" : "0")
              << " track_ttl=" << metric_cfg_.track_ttl_frames
              << " match_iou=" << metric_cfg_.match_iou_threshold
              << " kps_alpha=" << metric_cfg_.kps_alpha
              << " scalar_alpha=" << metric_cfg_.scalar_alpha);

    // ── Model warmup: trigger lazy context creation with dummy inputs ──
    {
        auto t_warmup_start = std::chrono::steady_clock::now();
        int warmed = 0;

        if (det_loaded_) {
            cv::Mat dummy_det(352, 352, CV_8UC3, cv::Scalar(128, 128, 128));
            std::vector<FastestDet> tmp_dets;
            infer_fastestdet_rknn(cfg_.det_onnx, dummy_det, det_labels_,
                                  cfg_.det_conf, tmp_dets, "", nullptr);
            ++warmed;
        }
        if (belt_loaded_) {
            cv::Mat dummy_cls(128, 96, CV_8UC1, cv::Scalar(128));
            MobilenetV3Result tmp_belt;
            infer_mobilenetv3_rknn(cfg_.belt_onnx, dummy_cls, belt_labels_, nullptr, tmp_belt);
            ++warmed;
        }
        if (babyseat_dir_loaded_) {
            cv::Mat dummy_cls(128, 96, CV_8UC1, cv::Scalar(128));
            MobilenetV3Result tmp_dir;
            infer_mobilenetv3_rknn(cfg_.babyseat_dir_onnx, dummy_cls, babyseat_dir_labels_, nullptr, tmp_dir);
            ++warmed;
        }
        if (age_gender_loaded_) {
            cv::Mat dummy_face(128, 96, CV_8UC1, cv::Scalar(128));
            AgeGenderRknnResult tmp_ag;
            infer_age_gender_rknn(cfg_.age_onnx, cfg_.gender_onnx, dummy_face,
                                  age_labels_, gender_labels_, nullptr, tmp_ag);
            ++warmed;
        }
        if (!cfg_.face_model.empty()) {
            cv::Mat dummy_bgr(240, 320, CV_8UC3, cv::Scalar(128, 128, 128));
            cv::Rect tmp_face;
            float tmp_score;
            detect_primary_face(dummy_bgr, cv::Rect(0, 0, 320, 240), cfg_, tmp_face, tmp_score);
            ++warmed;
        }
        if (!cfg_.mono_model.empty()) {
            // Warmup mono on its persistent worker thread
            cv::Mat dummy_mono(cfg_.mono_input.height, cfg_.mono_input.width, CV_8UC1, cv::Scalar(128));
            {
                std::lock_guard<std::mutex> lk(mono_mu_);
                mono_done_ = false;
                mono_result_ = {};
                const std::string mono_model = cfg_.mono_model;
                const std::string mono_depth_model = cfg_.mono_depth_model;
                const bool mono_int8 = cfg_.mono_int8_input;
                const cv::Size mono_input = cfg_.mono_input;
                mono_task_.func = [mono_model, mono_depth_model, dummy_mono, mono_int8, mono_input, this]() {
                    cv::Mat d;
                    const bool warm_ok =
                        infer_lite_mono_rknn(mono_model, dummy_mono, mono_input,
                                             mono_int8, nullptr, d, true, mono_depth_model);
                    this->mono_result_.ok = warm_ok;
                    this->mono_result_.depth_raw = std::move(d);
                };
                mono_has_task_ = true;
            }
            mono_cv_ready_.notify_one();
            {
                std::unique_lock<std::mutex> lk(mono_mu_);
                mono_cv_done_.wait(lk, [this] { return mono_done_; });
            }
            ++warmed;
        }
        auto warm_front_worker = [&](size_t worker_idx) -> bool {
            auto& worker = seat_workers_[worker_idx];
            bool ok = true;
            {
                std::lock_guard<std::mutex> lk(worker.mu);
                worker.done = false;
                worker.task.func = [&, this]() {
                    bool task_ok = true;
                    try {
                        static thread_local std::unique_ptr<RTMPoseRKNN> pose;
                        static thread_local std::string pose_model_path;
                        if (pose_loaded_) {
                            if (!pose || pose_model_path != cfg_.pose_onnx) {
                                pose = std::make_unique<RTMPoseRKNN>();
                                if (!pose->loadModel(cfg_.pose_onnx)) {
                                    DMS_LOG_ERROR("warmup pose rknn load failed");
                                    task_ok = false;
                                } else {
                                    pose_model_path = cfg_.pose_onnx;
                                }
                            }
                            if (task_ok) {
                                cv::Mat dummy_pose(256, 256, CV_8UC3, cv::Scalar(128, 128, 128));
                                pose->setPadding(read_env_float("RTMPOSE_RKNN_PADDING", 1.25f));
                                pose->setSimccSplitRatio(2);
                                (void)pose->infer(dummy_pose, {32.f, 32.f, 224.f, 224.f}, 0.0f);
                            }
                        }
                        if (task_ok && belt_loaded_) {
                            cv::Mat dummy_cls(128, 96, CV_8UC1, cv::Scalar(128));
                            MobilenetV3Result tmp_belt;
                            (void)infer_mobilenetv3_rknn(cfg_.belt_onnx, dummy_cls,
                                                         belt_labels_, nullptr, tmp_belt);
                        }
                        if (task_ok && age_gender_loaded_) {
                            cv::Mat dummy_face(128, 96, CV_8UC1, cv::Scalar(128));
                            AgeGenderRknnResult tmp_ag;
                            (void)infer_age_gender_rknn(cfg_.age_onnx, cfg_.gender_onnx, dummy_face,
                                                        age_labels_, gender_labels_, nullptr, tmp_ag);
                        }
                    } catch (const std::exception& e) {
                        DMS_LOG_ERROR("front worker warmup rknn exception: " << e.what());
                        task_ok = false;
                    } catch (...) {
                        DMS_LOG_ERROR("front worker warmup rknn unknown exception");
                        task_ok = false;
                    }
                    if (!task_ok) {
                        std::lock_guard<std::mutex> lk(worker.mu);
                        ok = false;
                    }
                };
                worker.has_task = true;
            }
            worker.cv_ready.notify_one();
            std::unique_lock<std::mutex> lk(worker.mu);
            worker.cv_done.wait(lk, [&worker] { return worker.done; });
            return ok;
        };
        if (pose_loaded_ || belt_loaded_ || age_gender_loaded_ || !cfg_.face_model.empty()) {
            int front_workers_warmed = 0;
            for (size_t i = 0; i < seat_workers_.size(); ++i) {
                if (warm_front_worker(i)) {
                    ++front_workers_warmed;
                }
            }
            warmed += front_workers_warmed;
        }
        if (!cfg_.face_model.empty()) {
            auto warm_face_worker = [&](size_t worker_idx) -> bool {
                auto& worker = seat_face_workers_[worker_idx];
                bool ok = true;
                {
                    std::lock_guard<std::mutex> lk(worker.mu);
                    worker.done = false;
                    worker.task.func = [&, this]() {
                        try {
                            cv::Mat dummy_bgr(240, 320, CV_8UC3, cv::Scalar(128, 128, 128));
                            cv::Rect tmp_face;
                            float tmp_score = 0.f;
                            (void)detect_primary_face(dummy_bgr, cv::Rect(0, 0, 320, 240),
                                                      cfg_, tmp_face, tmp_score);
                        } catch (const std::exception& e) {
                            DMS_LOG_ERROR("front face worker warmup rknn exception: " << e.what());
                            std::lock_guard<std::mutex> lk2(worker.mu);
                            ok = false;
                        } catch (...) {
                            DMS_LOG_ERROR("front face worker warmup rknn unknown exception");
                            std::lock_guard<std::mutex> lk2(worker.mu);
                            ok = false;
                        }
                    };
                    worker.has_task = true;
                }
                worker.cv_ready.notify_one();
                std::unique_lock<std::mutex> lk(worker.mu);
                worker.cv_done.wait(lk, [&worker] { return worker.done; });
                return ok;
            };
            int front_face_workers_warmed = 0;
            for (size_t i = 0; i < seat_face_workers_.size(); ++i) {
                if (warm_face_worker(i)) {
                    ++front_face_workers_warmed;
                }
            }
            warmed += front_face_workers_warmed;
        }

        auto t_warmup_end = std::chrono::steady_clock::now();
        auto warmup_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             t_warmup_end - t_warmup_start).count();
        DMS_LOG_INFO("[warmup rknn] " << warmed << " models warmed in " << warmup_ms << " ms");
    }

    return det_loaded_ && belt_loaded_ && pose_loaded_;
}

// ─── run() ──────────────────────────────────────────────────────────────────

bool PersonPipeline::run(const cv::Mat& bgr, const cv::Mat& depth_measured, const cv::Mat& ir_raw,
                         std::vector<PersonResult>& out_results) {
    out_results.clear();
    if (!det_loaded_ || !belt_loaded_ || !pose_loaded_) {
        DMS_LOG_ERROR("pipeline not loaded");
        return false;
    }
    if (bgr.empty()) return false;

    const auto t_frame_start = std::chrono::steady_clock::now();
    const unsigned long long dbg_frame = debug_frame_seq_++;
    const int wait_timeout_ms = std::max(0, read_env_int("DMS_RKNN_WAIT_TIMEOUT_MS", 5000));
    const bool disable_face_worker = read_env_bool("DMS_RKNN_DISABLE_FACE_WORKER", false);
    const bool disable_front_parallel = read_env_bool("DMS_RKNN_DISABLE_FRONT_PARALLEL", false);
    const bool disable_mono = read_env_bool("DMS_RKNN_DISABLE_MONO", false);
    const bool disable_mono_parallel = read_env_bool("DMS_RKNN_DISABLE_MONO_PARALLEL", false);
    static bool wait_cfg_logged = false;
    if (!wait_cfg_logged) {
        wait_cfg_logged = true;
        DMS_LOG_INFO("[pipeline rknn] wait timeout_ms=" << wait_timeout_ms
                  << " disable_face_worker=" << (disable_face_worker ? "1" : "0")
                  << " disable_front_parallel=" << (disable_front_parallel ? "1" : "0")
                  << " disable_mono=" << (disable_mono ? "1" : "0")
                  << " disable_mono_parallel=" << (disable_mono_parallel ? "1" : "0")
                  << " (set DMS_RKNN_WAIT_TIMEOUT_MS=0 to disable)");
    }

    FramePreprocessed frame;
    if (!prepare_frame_preprocessed(bgr, ir_raw, cfg_.mono_input,
                                    !cfg_.mono_model.empty(), frame)) {
        DMS_LOG_ERROR("frame preprocess failed");
        return false;
    }

    // Apply dashboard ROI override
    BehaviorOnnxConfig behavior_cfg = behavior_cfg_base_;
    if (!dashboard_roi_polygon_norm_override_.empty()) {
        behavior_cfg.use_dashboard_roi = true;
        behavior_cfg.dashboard_roi_polygon_norm = dashboard_roi_polygon_norm_override_;
    }
    SeatFilterConfig seat_filter_cfg = seat_filter_cfg_;
    if (front_left_seat_roi_override_valid_) {
        seat_filter_cfg.use_front_left_roi = true;
        seat_filter_cfg.front_left_roi_norm = front_left_seat_roi_norm_override_;
    }
    if (front_right_seat_roi_override_valid_) {
        seat_filter_cfg.use_front_right_roi = true;
        seat_filter_cfg.front_right_roi_norm = front_right_seat_roi_norm_override_;
    }

    // Temporal state management
    if (reset_temporal_state_requested_) {
        reset_temporal_state_requested_ = false;
        behavior_tracks_.clear();
        behavior_frame_id_ = 0;
        behavior_next_track_id_ = 0;
        metric_tracks_.clear();
        metric_frame_id_ = 0;
        metric_next_track_id_ = 0;
        bodytype_smoothers_.clear();
    }
    if (behavior_cfg.enable) {
        ++behavior_frame_id_;
        cleanup_behavior_tracks(behavior_tracks_, behavior_frame_id_, behavior_cfg);
    } else {
        behavior_tracks_.clear();
        behavior_frame_id_ = 0;
        behavior_next_track_id_ = 0;
    }
    if (metric_cfg_.enable) {
        ++metric_frame_id_;
        cleanup_metric_tracks(metric_tracks_, metric_frame_id_, metric_cfg_);
    } else {
        metric_tracks_.clear();
        metric_frame_id_ = 0;
        metric_next_track_id_ = 0;
    }

    const cv::Mat& ir_gray = frame.ir_gray_u8;
    const CameraParam& cam = cfg_.cam;

    // convert measured depth to meters (float) for scale/shift calibration
    cv::Mat depth_meas_m;
    if (!depth_measured.empty() && depth_measured.type() == CV_16UC1) {
        depth_measured.convertTo(depth_meas_m, CV_32F, cam.depth_scale * 0.001);
    }

    DMS_LOG_DEBUG("[pipeline] det=" << cfg_.det_onnx
              << " belt=" << cfg_.belt_onnx
              << " pose=" << cfg_.pose_onnx
              << " mono=" << (cfg_.mono_model.empty() ? "(none)" : cfg_.mono_model)
              << (cfg_.mono_depth_model.empty() ? "" : (" + " + cfg_.mono_depth_model)));

    // Launch lite-mono depth estimation on persistent worker thread (parallel with detection)
    cv::Mat depth_est;
    float used_scale = 1.f, used_shift = 0.f;
    const cv::Mat& mono_ir = frame.mono_ir;
    if (mono_faulted_ && !mono_fault_logged_) {
        mono_fault_logged_ = true;
        DMS_LOG_WARN("[pipeline rknn] mono worker disabled after previous timeout");
    }
    const bool run_mono = !cfg_.mono_model.empty() && !mono_ir.empty() &&
                          !disable_mono && !mono_faulted_;
    bool mono_task_started = false;

    if (run_mono && !disable_mono_parallel) {
        const std::string mono_model = cfg_.mono_model;
        const std::string mono_depth_model = cfg_.mono_depth_model;
        const cv::Mat mono_ir_norm = frame.mono_ir_norm;
        const cv::Mat mono_ir_task = mono_ir;
        const cv::Size mono_ir_size = mono_ir.size();
        const cv::Size mono_input_size = cfg_.mono_input;
        const bool mono_int8 = cfg_.mono_int8_input;
        const double mono_preprocess_ms = frame.mono_preprocess_ms;
        const bool mono_stable_mode = read_env_bool("LITE_MONO_STABLE_MODE", true);

        {
            std::lock_guard<std::mutex> lk(mono_mu_);
            mono_done_ = false;
            mono_result_ = {};
            mono_debug_stage_ = "queued";
            mono_task_.func = [this, mono_model, mono_depth_model,
                               mono_ir_norm, mono_ir_task, mono_ir_size,
                               mono_input_size, mono_int8, mono_preprocess_ms,
                               mono_stable_mode]() {
                {
                    std::lock_guard<std::mutex> lk(this->mono_mu_);
                    this->mono_debug_stage_ = "mono_infer";
                }
                cv::Mat depth_raw;
                bool ok = false;
                if (!mono_ir_norm.empty()) {
                    ok = infer_lite_mono_rknn_preprocessed(mono_model,
                                                           mono_ir_norm,
                                                           mono_ir_size,
                                                           mono_int8,
                                                           /*target*/nullptr,
                                                           depth_raw,
                                                           mono_stable_mode,
                                                           mono_preprocess_ms,
                                                           mono_depth_model);
                } else {
                    ok = infer_lite_mono_rknn(mono_model, mono_ir_task, mono_input_size,
                                              mono_int8, /*target*/nullptr, depth_raw,
                                              mono_stable_mode, mono_depth_model);
                }
                {
                    std::lock_guard<std::mutex> lk(this->mono_mu_);
                    this->mono_result_.ok = ok;
                    this->mono_result_.depth_raw = std::move(depth_raw);
                    this->mono_debug_stage_ = ok ? "mono_done" : "mono_failed";
                }
            };
            mono_has_task_ = true;
        }
        mono_cv_ready_.notify_one();
        mono_task_started = true;
    }

    bool mono_collected = false;
    auto collect_mono_result = [&]() -> bool {
        if (mono_collected || !run_mono) return true;
        mono_collected = true;
        auto t_mono_start = std::chrono::steady_clock::now();

        if (!mono_task_started) {
            cv::Mat depth_raw;
            const std::string mono_model = cfg_.mono_model;
            const std::string mono_depth_model = cfg_.mono_depth_model;
            const bool mono_int8 = cfg_.mono_int8_input;
            const double mono_preprocess_ms = frame.mono_preprocess_ms;
            const bool mono_stable_mode = read_env_bool("LITE_MONO_STABLE_MODE", true);
            const bool mono_ok = !frame.mono_ir_norm.empty()
                ? infer_lite_mono_rknn_preprocessed(mono_model,
                                                    frame.mono_ir_norm,
                                                    mono_ir.size(),
                                                    mono_int8,
                                                    /*target*/nullptr,
                                                    depth_raw,
                                                    mono_stable_mode,
                                                    mono_preprocess_ms,
                                                    mono_depth_model)
                : infer_lite_mono_rknn(mono_model, mono_ir, cfg_.mono_input,
                                       mono_int8, /*target*/nullptr, depth_raw,
                                       mono_stable_mode, mono_depth_model);
            mono_result_.ok = mono_ok;
            mono_result_.depth_raw = std::move(depth_raw);
        } else {
            std::unique_lock<std::mutex> lk(mono_mu_);
            if (wait_timeout_ms > 0) {
                const bool ready = mono_cv_done_.wait_for(
                    lk, std::chrono::milliseconds(wait_timeout_ms), [this] { return mono_done_; });
                if (!ready) {
                    const std::string timed_out_stage = mono_debug_stage_;
                    mono_faulted_ = true;
                    mono_debug_stage_ = "mono_timeout";
                    DMS_LOG_ERROR("[pipeline rknn] wait timeout frame=" << dbg_frame
                                  << " worker=mono"
                                  << " stage=" << timed_out_stage
                                  << " timeout_ms=" << wait_timeout_ms);
                    return false;
                }
            } else {
                mono_cv_done_.wait(lk, [this] { return mono_done_; });
            }
        }

        const bool mono_ok = mono_result_.ok;
        cv::Mat& depth_raw = mono_result_.depth_raw;
        if (!mono_ok) {
            DMS_LOG_WARN("[pipeline] lite-mono rknn failed, continue without estimated depth");
        } else {
            calibrate_depth(depth_raw, depth_meas_m, cfg_.mono_calib_path,
                            depth_est, used_scale, used_shift);
            cfg_.mono_scale = used_scale;
            cfg_.mono_shift = used_shift;
            cfg_.mono_calib_loaded = true;
            if (cfg_.mono_calib_path.empty() && !depth_measured.empty()) {
                std::string auto_path = "modules/lite-mono/auto_calib.yaml";
                save_mono_calib(auto_path, used_scale, used_shift);
            }
            DMS_LOG_DEBUG("[lite-mono] used scale=" << used_scale << " shift=" << used_shift);
            if (read_env_bool("LITE_MONO_DUMP_VIS", false)) {
                cv::Mat depth_vis;
                cv::normalize(depth_est, depth_vis, 0, 255, cv::NORM_MINMAX);
                depth_vis.convertTo(depth_vis, CV_8U);
                cv::applyColorMap(depth_vis, depth_vis, cv::COLORMAP_MAGMA);
                cv::imwrite("modules/lite-mono/last_pred_depth.png", depth_vis);
            }
            auto t_mono_end = std::chrono::steady_clock::now();
            auto mono_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_mono_end - t_mono_start).count();
            DMS_LOG_INFO("[lite-mono rknn] infer+calib time = " << mono_ms << " ms");
        }
        return true;
    };
    auto fail_with_mono_cleanup = [&]() -> bool {
        if (run_mono && !mono_collected) {
            (void)collect_mono_result();
        }
        return false;
    };

    // 1) detection (RKNN — runs in parallel with mono)
    std::vector<FastestDet> dets;
    try {
        auto t_det_start = std::chrono::steady_clock::now();
        bool det_ok = infer_fastestdet_rknn(cfg_.det_onnx, frame.bgr, det_labels_,
                                            cfg_.det_conf, dets, "", nullptr);
        if (!det_ok) {
            DMS_LOG_ERROR("fastestdet rknn failed");
            return fail_with_mono_cleanup();
        }
        auto t_det_end = std::chrono::steady_clock::now();
        auto det_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_det_end - t_det_start).count();
        DMS_LOG_INFO("[det] persons=" << dets.size() << " time=" << det_ms << " ms");
    } catch (const std::exception& e) {
        DMS_LOG_ERROR("fastestdet rknn exception: " << e.what());
        return fail_with_mono_cleanup();
    }

    struct ResultPostMeta {
        bool log_behavior{false};
        BehaviorEvalResult behavior_eval;
    };

    const float pose_padding = read_env_float("RTMPOSE_RKNN_PADDING", 1.25f);
    const float pose_kpt_thr = read_env_float("RTMPOSE_RKNN_KPT_THR", 0.3f);

    bool detected_profile = false;
    bool use_imagenet_norm = true;
    detected_profile = detect_pose_imagenet_norm(cfg_.pose_onnx, use_imagenet_norm);
    if (std::getenv("RTMPOSE_RKNN_USE_IMAGENET_NORM") == nullptr) {
        setenv("RTMPOSE_RKNN_USE_IMAGENET_NORM", use_imagenet_norm ? "1" : "0", 1);
    }
    if (std::getenv("RTMPOSE_RKNN_FORCE_UINT8") == nullptr) {
        setenv("RTMPOSE_RKNN_FORCE_UINT8", use_imagenet_norm ? "0" : "1", 1);
    }
    if (!run_cfg_logged_) {
        run_cfg_logged_ = true;
        DMS_LOG_INFO("[pose] rknn opts padding=" << pose_padding
                  << " kpt_thr=" << pose_kpt_thr
                  << " profile=" << (use_imagenet_norm ? "imagenet_norm+float" : "raw_u8")
                  << " source=" << (detected_profile ? "pipeline.json" : "default(fp32)"));
    }

    static const std::array<const char*, 4> kBabySeatAliases = {
        "babyseat", "childseat", "childcarrier", "safetyseat"
    };
    const int passenger_cls = cfg_.det_person_cls;
    const int babyseat_cls = infer_class_from_aliases(det_labels_, kBabySeatAliases);

    // 3) seat filtering
    std::vector<SeatCandidate> front_left_candidates;
    std::vector<SeatCandidate> front_right_candidates;
    std::vector<SeatCandidate> rear_candidates;
    int skipped_non_target = 0;
    int skipped_babyseat_non_copilot = 0;
    for (const auto& d : dets) {
        const bool is_passenger = (passenger_cls >= 0 && d.cls == passenger_cls);
        const bool is_babyseat = (babyseat_cls >= 0 && d.cls == babyseat_cls);
        if (!is_passenger && !is_babyseat) {
            ++skipped_non_target;
            continue;
        }
        cv::Rect rect(cv::Point(d.x1, d.y1), cv::Point(d.x2, d.y2));
        rect = clampRect(rect, frame.bgr.size());
        if (rect.area() <= 0) continue;

        SeatCandidate cand;
        cand.rect = rect;
        cand.expanded_rect = enlarge_rect(rect, cfg_.cls_crop_expand_ratio, frame.bgr.size());
        cand.score = d.score;
        cand.cls = d.cls;
        cand.region = classify_seat_region(rect, frame.bgr.size(), seat_filter_cfg);
        cand.is_passenger = is_passenger;
        cand.is_babyseat = is_babyseat;
        cand.seat_roi_filter_enabled = has_manual_front_seat_roi(seat_filter_cfg, cand.region);
        cand.seat_roi_overlap_area = cand.seat_roi_filter_enabled
            ? front_seat_roi_overlap_area(rect, cand.region, frame.bgr.size(), seat_filter_cfg)
            : 0.f;
        if (cand.is_babyseat && cand.region != SeatRegion::FrontLeft) {
            ++skipped_babyseat_non_copilot;
            continue;
        }
        if (cand.region == SeatRegion::FrontLeft) {
            front_left_candidates.push_back(cand);
        } else if (cand.region == SeatRegion::FrontRight) {
            front_right_candidates.push_back(cand);
        } else {
            rear_candidates.push_back(cand);
        }
    }

    std::vector<SeatCandidate> selected_candidates;
    const SeatCandidate* primary_face_left = find_largest_passenger_candidate(front_left_candidates);
    const SeatCandidate* primary_face_right = find_largest_passenger_candidate(front_right_candidates);
    append_selected_candidates(front_left_candidates, seat_filter_cfg.front_keep_largest_only, selected_candidates);
    append_selected_candidates(front_right_candidates, seat_filter_cfg.front_keep_largest_only, selected_candidates);
    selected_candidates.insert(selected_candidates.end(),
                               rear_candidates.begin(), rear_candidates.end());
    DMS_LOG_DEBUG("[seat filter rknn] front_left_raw=" << front_left_candidates.size()
              << " front_right_raw=" << front_right_candidates.size()
              << " rear_raw=" << rear_candidates.size()
              << " selected=" << selected_candidates.size()
              << " skipped_non_target=" << skipped_non_target
              << " skipped_babyseat_non_copilot=" << skipped_babyseat_non_copilot);

    struct Candidate2DOutput {
        bool valid{false};
        PersonResult result;
        ResultPostMeta post_meta;
    };
    struct BatchStats {
        bool ok{true};
        int pose_calls{0};
        int pose_nonempty{0};
    };

    std::vector<Candidate2DOutput> candidate_outputs(selected_candidates.size());
    std::vector<size_t> front_left_indices;
    std::vector<size_t> front_right_indices;
    std::vector<size_t> fallback_indices;
    front_left_indices.reserve(front_left_candidates.size());
    front_right_indices.reserve(front_right_candidates.size());
    fallback_indices.reserve(rear_candidates.size() + 4);
    for (size_t i = 0; i < selected_candidates.size(); ++i) {
        const auto& cand = selected_candidates[i];
        if (cand.is_passenger && cand.region == SeatRegion::FrontLeft) {
            front_left_indices.push_back(i);
        } else if (cand.is_passenger && cand.region == SeatRegion::FrontRight) {
            front_right_indices.push_back(i);
        } else {
            fallback_indices.push_back(i);
        }
    }

    auto process_candidate_indices = [&](const std::vector<size_t>& indices,
                                         BatchStats& stats,
                                         int front_worker_idx) {
        static thread_local std::unique_ptr<RTMPoseRKNN> pose;
        static thread_local std::string pose_model_path;
        SeatWorker* seat_worker = (front_worker_idx >= 0)
            ? &seat_workers_[static_cast<size_t>(front_worker_idx)] : nullptr;
        auto set_seat_stage = [&](const char* stage) {
            if (!seat_worker) return;
            std::lock_guard<std::mutex> lk(seat_worker->mu);
            seat_worker->debug_stage = stage;
        };
        auto ensure_pose = [&]() -> RTMPoseRKNN* {
            if (!pose || !pose->isLoaded() || pose_model_path != cfg_.pose_onnx) {
                set_seat_stage("pose_load");
                pose = std::make_unique<RTMPoseRKNN>();
                if (!pose->loadModel(cfg_.pose_onnx)) {
                    DMS_LOG_ERROR("load pose rknn failed");
                    stats.ok = false;
                    return nullptr;
                }
                pose_model_path = cfg_.pose_onnx;
                DMS_LOG_INFO("[pose] model loaded: " << pose_model_path);
            }
            pose->setPadding(pose_padding);
            pose->setSimccSplitRatio(2);
            return pose.get();
        };

        for (size_t idx : indices) {
            if (!stats.ok) return;

            const auto& cand = selected_candidates[idx];
            const cv::Rect rect = cand.rect;
            const cv::Rect expanded_rect = cand.expanded_rect;
            const bool is_rear = (cand.region == SeatRegion::Rear);
            const std::string seat_name = seat_region_name(cand.region);
            const std::string det_label = person_class_label(det_labels_, cand.cls);
            auto& slot = candidate_outputs[idx];
            set_seat_stage("candidate_start");

            if (cand.is_babyseat) {
                set_seat_stage("babyseat_dir");
                MobilenetV3Result babyseat_dir;
                bool babyseat_dir_ok = false;
                long long babyseat_dir_ms = 0;
                if (babyseat_dir_loaded_) {
                    const auto t_dir_start = std::chrono::steady_clock::now();
                    try {
                        cv::Mat babyseat_input = ir_gray(expanded_rect).clone();
                        babyseat_dir_ok = infer_mobilenetv3_rknn(
                            cfg_.babyseat_dir_onnx, babyseat_input, babyseat_dir_labels_, nullptr, babyseat_dir);
                    } catch (const std::exception& e) {
                        DMS_LOG_ERROR("babyseat direction rknn exception: " << e.what());
                    }
                    const auto t_dir_end = std::chrono::steady_clock::now();
                    babyseat_dir_ms =
                        std::chrono::duration_cast<std::chrono::milliseconds>(t_dir_end - t_dir_start).count();
                }

                PersonResult r;
                r.det = Detection{rect, cand.score, cand.cls};
                r.det_label = det_label;
                r.seat_region = seat_name;
                if (babyseat_dir_ok) {
                    r.babyseat_dir_label = babyseat_dir.label;
                    r.babyseat_dir_prob = babyseat_dir.probability;
                }
                slot.result = std::move(r);
                slot.post_meta = ResultPostMeta{};
                slot.valid = true;
                DMS_LOG_INFO("[babyseat rknn] region=" << seat_name
                          << " dir=" << (babyseat_dir_ok ? babyseat_dir.label : "n/a")
                          << " prob=" << (babyseat_dir_ok ? babyseat_dir.probability : 0.f)
                          << " dir_ms=" << babyseat_dir_ms);
                continue;
            }

            const bool face_target = !cfg_.face_model.empty() &&
                is_primary_face_candidate(cand, primary_face_left, primary_face_right);
            if (is_rear && seat_filter_cfg.rear_bbox_only) {
                set_seat_stage("rear_bbox_only");
                PersonResult r;
                r.det = Detection{rect, cand.score, cand.cls};
                r.det_label = det_label;
                r.seat_region = seat_name;
                r.bbox_only = true;
                r.belt_label = "rear_only";
                r.belt_prob = 0.f;
                slot.result = std::move(r);
                slot.post_meta = ResultPostMeta{};
                slot.valid = true;
                DMS_LOG_DEBUG("[person rknn] type=" << det_label
                          << " region=" << seat_name << " bbox-only=1");
                continue;
            }

            RTMPoseRKNN* pose_runner = ensure_pose();
            if (!pose_runner) return;

            cv::Rect face_bbox;
            std::vector<cv::Point2f> face_landmarks;
            float face_score = 0.f;
            bool has_face = false;
            long long face_ms = 0;
            struct FaceTaskState {
                cv::Rect bbox;
                std::vector<cv::Point2f> landmarks;
                float score{0.f};
                bool has_face{false};
                long long elapsed_ms{0};
            } face_task;
            const bool use_face_worker =
                !disable_face_worker && face_target && front_worker_idx >= 0;
            auto wait_face_task = [&]() -> bool {
                if (!use_face_worker) return true;
                auto& worker = seat_face_workers_[static_cast<size_t>(front_worker_idx)];
                std::unique_lock<std::mutex> lk(worker.mu);
                if (wait_timeout_ms > 0) {
                    const bool ready = worker.cv_done.wait_for(
                        lk, std::chrono::milliseconds(wait_timeout_ms), [&worker] { return worker.done; });
                    if (!ready) {
                        DMS_LOG_ERROR("[pipeline rknn] wait timeout frame=" << dbg_frame
                                      << " worker=seat_face[" << front_worker_idx << "]"
                                      << " seat=" << seat_name
                                      << " stage=" << worker.debug_stage
                                      << " timeout_ms=" << wait_timeout_ms);
                        stats.ok = false;
                        return false;
                    }
                } else {
                    worker.cv_done.wait(lk, [&worker] { return worker.done; });
                }
                return true;
            };
            if (use_face_worker) {
                auto& worker = seat_face_workers_[static_cast<size_t>(front_worker_idx)];
                {
                    std::lock_guard<std::mutex> lk(worker.mu);
                    worker.done = false;
                    worker.debug_stage = "queued";
                    worker.task.func = [&]() {
                        const auto t_face_start = std::chrono::steady_clock::now();
                        {
                            std::lock_guard<std::mutex> lk2(worker.mu);
                            worker.debug_stage = "face_detect";
                        }
                        try {
                            face_task.has_face = detect_primary_face(
                                frame.bgr, rect, cfg_, face_task.bbox, face_task.score, &face_task.landmarks);
                        } catch (const std::exception& e) {
                            DMS_LOG_ERROR("face rknn exception: " << e.what());
                            face_task.has_face = false;
                            face_task.bbox = cv::Rect();
                            face_task.landmarks.clear();
                            face_task.score = 0.f;
                        }
                        const auto t_face_end = std::chrono::steady_clock::now();
                        face_task.elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                                   t_face_end - t_face_start).count();
                    };
                    worker.has_task = true;
                }
                worker.cv_ready.notify_one();
            }
            if (face_target) {
                if (!use_face_worker) {
                    const auto t_face_start = std::chrono::steady_clock::now();
                    has_face = detect_primary_face(frame.bgr, rect, cfg_, face_bbox, face_score, &face_landmarks);
                    const auto t_face_end = std::chrono::steady_clock::now();
                    face_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  t_face_end - t_face_start).count();
                }
            }

            std::vector<float> bbox{static_cast<float>(rect.x), static_cast<float>(rect.y),
                                    static_cast<float>(rect.x + rect.width),
                                    static_cast<float>(rect.y + rect.height)};
            std::vector<cv::Point2f> kps2d;
            const auto t_pose_start = std::chrono::steady_clock::now();
            set_seat_stage("pose");
            try {
                kps2d = pose_runner->infer(frame.bgr, bbox, pose_kpt_thr);
                ++stats.pose_calls;
                if (!kps2d.empty()) ++stats.pose_nonempty;
            } catch (const std::exception& e) {
                DMS_LOG_ERROR("pose rknn exception: " << e.what());
            }
            const auto t_pose_end = std::chrono::steady_clock::now();

            if (use_face_worker) {
                if (!wait_face_task()) return;
                face_bbox = face_task.bbox;
                face_landmarks = std::move(face_task.landmarks);
                face_score = face_task.score;
                has_face = face_task.has_face;
                face_ms = face_task.elapsed_ms;
            }

            const bool age_gender_has_face = has_face && face_bbox.area() > 0;
            const bool age_gender_has_landmarks = age_gender_has_face && face_landmarks.size() == 5;
            std::string age_gender_crop_source = age_gender_has_face ? "face" : "none";
            const cv::Rect age_gender_rect = age_gender_has_face
                ? enlarge_rect(face_bbox, cfg_.age_gender_crop_expand_ratio, frame.bgr.size())
                : cv::Rect();

            cv::Rect upper_body_rect;
            bool has_upper_body = get_upper_body_rect(kps2d, frame.bgr.size(), upper_body_rect, 20);
            if (!has_upper_body) {
                upper_body_rect = rect;
            } else if (!is_reasonable_upper_body_rect(upper_body_rect, rect)) {
                DMS_LOG_DEBUG("[person rknn] upper body rect rejected, fallback to det bbox");
                upper_body_rect = rect;
            }
            cv::Mat belt_input = ir_gray(upper_body_rect).clone();

            MobilenetV3Result belt;
            const auto t_belt_start = std::chrono::steady_clock::now();
            bool belt_ok = false;
            set_seat_stage("belt");
            try {
                belt_ok = infer_mobilenetv3_rknn(cfg_.belt_onnx, belt_input, belt_labels_, nullptr, belt);
            } catch (const std::exception& e) {
                DMS_LOG_ERROR("belt rknn exception: " << e.what());
            }
            if (!belt_ok) {
                belt.index = -1;
                belt.label = "unknown";
                belt.probability = 0.f;
            }
            const auto t_belt_end = std::chrono::steady_clock::now();
            const auto belt_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(t_belt_end - t_belt_start).count();
            const auto pose_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(t_pose_end - t_pose_start).count();

            AgeGenderRknnResult age_gender;
            bool age_gender_ok = false;
            long long age_gender_ms = 0;
            cv::Mat age_gender_input;
            const bool age_gender_should_run = !is_rear && age_gender_loaded_ && age_gender_has_face;
            if (age_gender_should_run) {
                const auto t_age_gender_start = std::chrono::steady_clock::now();
                set_seat_stage("age_gender");
                try {
                    if (age_gender_has_landmarks &&
                        build_aligned_face_crop_gray(ir_gray, face_landmarks, age_gender_input)) {
                        age_gender_crop_source = "aligned_face";
                    }
                    if (age_gender_input.empty()) {
                        age_gender_input = ir_gray(age_gender_rect).clone();
                        if (!age_gender_input.empty()) {
                            age_gender_crop_source = "face";
                        }
                    }
                    age_gender_ok = infer_age_gender_rknn(
                        cfg_.age_onnx, cfg_.gender_onnx, age_gender_input,
                        age_labels_, gender_labels_, nullptr, age_gender);
                } catch (const std::exception& e) {
                    DMS_LOG_ERROR("age-gender rknn exception: " << e.what());
                }
                const auto t_age_gender_end = std::chrono::steady_clock::now();
                age_gender_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    t_age_gender_end - t_age_gender_start).count();
            }
            const bool age_pass = age_gender_ok && (age_gender.age.probability >= cfg_.age_score_threshold);
            const bool gender_pass = age_gender_ok && (age_gender.gender.probability >= cfg_.gender_score_threshold);
            const std::string age_label_out = age_pass ? age_gender.age.label : std::string();
            const float age_prob_out = age_gender_ok ? age_gender.age.probability : 0.f;
            const std::string gender_label_out = gender_pass ? age_gender.gender.label : std::string();
            const float gender_prob_out = age_gender_ok ? age_gender.gender.probability : 0.f;

            DMS_LOG_INFO("[person rknn] type=" << det_label
                      << " region=" << seat_name
                      << " age_gender_src=" << age_gender_crop_source
                      << " age_gender_run=" << (age_gender_should_run ? "1" : "0")
                      << " belt_ms=" << belt_ms << " pose_ms=" << pose_ms
                      << " age_gender_ms=" << age_gender_ms
                      << " face_target=" << (face_target ? "1" : "0")
                      << " face_found=" << (has_face ? "1" : "0")
                      << " face_ms=" << face_ms
                      << " belt_label=" << belt.label << " belt_prob=" << belt.probability
                      << " age=" << (age_label_out.empty() ? "n/a" : age_label_out)
                      << " age_prob=" << age_prob_out
                      << " gender=" << (gender_label_out.empty() ? "n/a" : gender_label_out)
                      << " gender_prob=" << gender_prob_out);

            PersonResult r;
            r.det = Detection{rect, cand.score, cand.cls};
            r.det_label = det_label;
            r.seat_region = seat_name;
            r.face_bbox = face_bbox;
            r.has_face = has_face;
            r.face_score = face_score;
            r.kps2d = std::move(kps2d);
            r.pose_angles = computeAdjacentJointAngles(r.kps2d);
            r.belt_label = belt.label;
            r.belt_prob = belt.probability;
            if (!age_label_out.empty()) {
                r.age_label = age_label_out;
            }
            if (!gender_label_out.empty()) {
                r.gender_label = gender_label_out;
            }
            r.age_prob = age_prob_out;
            r.gender_prob = gender_prob_out;

            BehaviorEvalResult behavior_eval;
            const bool behavior_allowed = behavior_cfg.enable &&
                (!seat_filter_cfg.behavior_only_copilot || cand.region == SeatRegion::FrontLeft);
            if (behavior_allowed) {
                set_seat_stage("behavior");
                behavior_eval = evaluate_behavior(r, frame.bgr.size(), behavior_cfg);
                r.foot_on_dashboard_raw = behavior_eval.foot_raw;
                r.head_near_dashboard_raw = behavior_eval.head_raw;
                r.foot_on_dashboard_score = behavior_eval.foot_score;
                r.head_near_dashboard_score = behavior_eval.head_score;
                r.foot_on_dashboard = behavior_eval.foot_raw;
                r.head_near_dashboard = behavior_eval.head_raw;
            }

            slot.result = std::move(r);
            slot.post_meta = ResultPostMeta{};
            slot.post_meta.log_behavior = true;
            slot.post_meta.behavior_eval = behavior_eval;
            slot.valid = true;
            set_seat_stage("candidate_done");
        }
    };

    auto submit_batch = [&](size_t worker_idx, const std::vector<size_t>& indices, BatchStats& stats) {
        if (indices.empty()) return false;
        auto& worker = seat_workers_[worker_idx];
        {
            std::lock_guard<std::mutex> lk(worker.mu);
            worker.done = false;
            worker.debug_stage = "queued";
            worker.task.func = [&, indices, worker_idx]() {
                process_candidate_indices(indices, stats, static_cast<int>(worker_idx));
            };
            worker.has_task = true;
        }
        worker.cv_ready.notify_one();
        return true;
    };
    auto wait_batch = [&](size_t worker_idx) -> bool {
        auto& worker = seat_workers_[worker_idx];
        std::unique_lock<std::mutex> lk(worker.mu);
        if (wait_timeout_ms > 0) {
            const bool ready = worker.cv_done.wait_for(
                lk, std::chrono::milliseconds(wait_timeout_ms), [&worker] { return worker.done; });
            if (!ready) {
                DMS_LOG_ERROR("[pipeline rknn] wait timeout frame=" << dbg_frame
                              << " worker=seat[" << worker_idx << "]"
                              << " stage=" << worker.debug_stage
                              << " timeout_ms=" << wait_timeout_ms);
                return false;
            }
        } else {
            worker.cv_done.wait(lk, [&worker] { return worker.done; });
        }
        return true;
    };

    BatchStats left_stats;
    BatchStats right_stats;
    BatchStats fallback_stats;
    bool left_submitted = false;
    bool right_submitted = false;
    if (disable_front_parallel) {
        process_candidate_indices(front_left_indices, left_stats, -1);
        process_candidate_indices(front_right_indices, right_stats, -1);
        process_candidate_indices(fallback_indices, fallback_stats, -1);
    } else {
        left_submitted = submit_batch(0, front_left_indices, left_stats);
        right_submitted = submit_batch(1, front_right_indices, right_stats);
        process_candidate_indices(fallback_indices, fallback_stats, -1);
        if (left_submitted && !wait_batch(0)) return fail_with_mono_cleanup();
        if (right_submitted && !wait_batch(1)) return fail_with_mono_cleanup();
    }
    if (!left_stats.ok || !right_stats.ok || !fallback_stats.ok) {
        return fail_with_mono_cleanup();
    }

    const int pose_calls =
        left_stats.pose_calls + right_stats.pose_calls + fallback_stats.pose_calls;
    const int pose_nonempty =
        left_stats.pose_nonempty + right_stats.pose_nonempty + fallback_stats.pose_nonempty;
    DMS_LOG_INFO("[pose] infer calls=" << pose_calls << " non_empty=" << pose_nonempty);

    if (run_mono && !collect_mono_result()) return false;

    cv::Mat depth_est_u16;
    if (!depth_est.empty()) {
        const double depth_est_to_raw_scale =
            1000.0 * ((cam.depth_scale > 0) ? (1.0 / cam.depth_scale) : 1.0);
        depth_est.convertTo(depth_est_u16, CV_16U, depth_est_to_raw_scale);
    }

    for (size_t i = 0; i < candidate_outputs.size(); ++i) {
        auto& slot = candidate_outputs[i];
        if (!slot.valid || !slot.post_meta.log_behavior) {
            continue;
        }

        PersonResult& r = slot.result;
        const auto& behavior_eval = slot.post_meta.behavior_eval;

        if (!depth_measured.empty()) {
            r.kps3d = keypointsTo3D(r.kps2d, depth_measured, cam);
            if (r.kps3d.size() > 6 && r.kps3d[5].z > 0 && r.kps3d[6].z > 0) {
                r.shoulder_dist_mm = distanceMm(r.kps3d[5], r.kps3d[6]);
            }
            HeightEstimateResult h = estimate_height_from_kps3d(r.kps3d, height_cfg_);
            r.upper_body_adj_dist_mm = std::move(h.adjacent_distances);
            r.upper_body_length_mm = h.upper_body_length_mm;
            r.height_mm = h.height_mm;
            r.height_mm_unclamped = h.height_mm_unclamped;
            r.height_conf = h.confidence;
        }

        if (!depth_est_u16.empty()) {
            r.kps3d_est = keypointsTo3D(r.kps2d, depth_est_u16, cam);
            if (r.kps3d_est.size() > 6 && r.kps3d_est[5].z > 0 && r.kps3d_est[6].z > 0) {
                r.shoulder_dist_mm_est = distanceMm(r.kps3d_est[5], r.kps3d_est[6]);
            }
            HeightEstimateResult h_est = estimate_height_from_kps3d(r.kps3d_est, height_cfg_);
            r.upper_body_adj_dist_mm_est = std::move(h_est.adjacent_distances);
            r.upper_body_length_mm_est = h_est.upper_body_length_mm;
            r.height_mm_est = h_est.height_mm;
            r.height_mm_est_unclamped = h_est.height_mm_unclamped;
            r.height_conf_est = h_est.confidence;
        }
        if (bodytype_model_.loaded) {
            BodyTypeResult bodytype = classify_bodytype_from_edges(
                r.upper_body_adj_dist_mm, r.upper_body_adj_dist_mm_est, bodytype_model_);
            r.bodytype_raw_label = bodytype.label;
            r.bodytype_raw_conf = bodytype.confidence;
            r.bodytype_raw_src = bodytype.source;
            r.bodytype_raw_distance = bodytype.distance;
            r.bodytype_raw_margin = bodytype.margin;
            r.bodytype_raw_valid_features = bodytype.valid_features;

            const std::string bodytype_key = r.seat_region.empty() ? "unassigned" : r.seat_region;
            bodytype = bodytype_smoothers_[bodytype_key].update(bodytype);
            r.bodytype_label = bodytype.label;
            r.bodytype_conf = bodytype.confidence;
            r.bodytype_src = bodytype.source;
            r.bodytype_distance = bodytype.distance;
            r.bodytype_margin = bodytype.margin;
            r.bodytype_valid_features = bodytype.valid_features;
        }

        auto fmt_mm = [](float v) {
            return (v > 0.f && std::isfinite(v)) ? cv::format("%.1f", v) : std::string("N/A");
        };
        float best_height_mm = -1.f;
        float best_height_conf = 0.f;
        bool best_from_est = false;
        bool has_best_height = select_preferred_height(r, best_height_mm, best_height_conf, best_from_est);
        DMS_LOG_INFO("[behavior rknn] region=" << r.seat_region
                  << " track=" << r.behavior_track_id
                  << " foot_raw=" << (r.foot_on_dashboard_raw ? 1 : 0)
                  << " foot=" << (r.foot_on_dashboard ? 1 : 0)
                  << " foot_score=" << r.foot_on_dashboard_score
                  << " foot_lr=" << cv::format("%.2f/%.2f",
                                               behavior_eval.foot_left_score,
                                               behavior_eval.foot_right_score)
                  << " ankle_vis_lr=" << (behavior_eval.foot_left_ankle_visible ? 1 : 0)
                  << "/" << (behavior_eval.foot_right_ankle_visible ? 1 : 0)
                  << " head_raw=" << (r.head_near_dashboard_raw ? 1 : 0)
                  << " head=" << (r.head_near_dashboard ? 1 : 0)
                  << " head_score=" << r.head_near_dashboard_score
                  << " height(best)_mm=" << fmt_mm(best_height_mm)
                  << " src=" << (has_best_height ? (best_from_est ? "est" : "meas") : "none")
                  << " conf_best=" << cv::format("%.2f", best_height_conf)
                  << " height(meas)_mm=" << fmt_mm(r.height_mm)
                  << " height(meas)_raw_mm=" << fmt_mm(r.height_mm_unclamped)
                  << " conf=" << cv::format("%.2f", r.height_conf)
                  << " height(est)_mm=" << fmt_mm(r.height_mm_est)
                  << " height(est)_raw_mm=" << fmt_mm(r.height_mm_est_unclamped)
                  << " conf_est=" << cv::format("%.2f", r.height_conf_est)
                  << " bodytype=" << (r.bodytype_label.empty() ? "n/a" : r.bodytype_label)
                  << " bodytype_conf=" << cv::format("%.2f", r.bodytype_conf)
                  << " bodytype_src=" << (r.bodytype_src.empty() ? "none" : r.bodytype_src)
                  << " bodytype_features=" << r.bodytype_valid_features
                  << " edges(meas)=[" << format_joint_distances_for_log(r.upper_body_adj_dist_mm) << "]"
                  << " edges(est)=[" << format_joint_distances_for_log(r.upper_body_adj_dist_mm_est) << "]"
                  << " face=" << (r.has_face ? "Y" : "N")
                  << " face_score=" << cv::format("%.2f", r.face_score));
    }

    out_results.reserve(candidate_outputs.size());
    for (auto& slot : candidate_outputs) {
        if (slot.valid) {
            out_results.push_back(std::move(slot.result));
        }
    }

    DMS_LOG_DEBUG("[pipeline rknn] frame total = "
              << std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now() - t_frame_start).count()
              << " ms  persons=" << out_results.size());

    return true;
}

/*
RKNN build (det uses .rknn model):
# 构建（按你的板端架构改 RKNN_ARCH）
cmake -S . -B build_rknn \
  -DBUILD_WITH_RKNN=ON \
  -DRKNN_API_ROOT=third_party/librknn_api \
  -DRKNN_ARCH=aarch64
cmake --build build_rknn --target person_pipeline_app -j4
*/
