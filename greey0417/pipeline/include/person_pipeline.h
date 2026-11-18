#pragma once

#include <string>
#include <vector>
#include <array>
#include <map>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <opencv2/opencv.hpp>

#include "detection.h"
#include "pose_depth.h"
#include "rtmpose.h"
#include "behavior_eval.h"
#include "metric_smooth.h"
#include "height_estimate.h"
#include "bodytype_classify.h"
#include "seat_filter.h"
#include "experiment_schedule.h"
// DMS_RKNN_WAIT_TIMEOUT_MS=5000 DMS_LOG_LEVEL=3 ./build_rknn/pipeline/person_pipeline_app ...

class PersonPipeline {
public:
    struct Config {
        std::string det_onnx;
        std::string det_labels;
        float det_conf{0.5f};
        int det_person_cls{-1};      // -1: accept all classes; otherwise keep this cls
        bool det_use_rknn{false}; // false -> ONNX, true -> RKNN

        std::string belt_onnx;
        std::string belt_labels;
        std::string babyseat_dir_onnx;
        std::string babyseat_dir_labels;
        std::string age_onnx;
        std::string gender_onnx;
        std::string age_labels;
        std::string gender_labels;
        float cls_crop_expand_ratio{0.1f};
        float age_gender_crop_expand_ratio{0.12f};
        float age_score_threshold{0.6f};
        float gender_score_threshold{0.6f};

        std::string pose_onnx;
        std::string face_model;
        float face_conf{0.3f};
        float face_iou{0.3f};

        // lite-mono depth estimation (optional)
        std::string mono_model;      // onnx or rknn path
        std::string mono_depth_model; // optional split depth RKNN paired with mono_model encoder
        bool mono_is_rknn{false};    // false: onnx path; true: rknn path
        cv::Size mono_input{384, 384};
        bool mono_int8_input{false}; // RKNN INT8 input
        std::string mono_calib_path; // JSON/YAML with {scale, shift}
        float mono_scale{1.f};       // used_scale after calib
        float mono_shift{0.f};       // used_shift after calib
        bool mono_calib_loaded{false};

        CameraParam cam{};

        // Body type classification from upper-body joint distances.
        std::string bodytype_model_path{"models/bodytype/bodytype_cluster_model.yml"};

        // Debug: save each model's input images with results in filenames
        std::string save_debug_dir;  // empty = disabled; set via --save-debug-images <dir>
    };

    explicit PersonPipeline(const Config& cfg);
    ~PersonPipeline();
    PersonPipeline(const PersonPipeline&) = delete;
    PersonPipeline& operator=(const PersonPipeline&) = delete;
    bool load();
    void setDashboardRoiPolygonNorm(const std::vector<cv::Point2f>& polygon) {
        dashboard_roi_polygon_norm_override_ = polygon;
    }
    void clearDashboardRoiPolygonNorm() {
        dashboard_roi_polygon_norm_override_.clear();
    }
    void setFrontLeftSeatRoiNorm(const cv::Rect2f& roi) {
        front_left_seat_roi_norm_override_ = roi;
        front_left_seat_roi_override_valid_ = roi.width > 0.f && roi.height > 0.f;
    }
    void setFrontRightSeatRoiNorm(const cv::Rect2f& roi) {
        front_right_seat_roi_norm_override_ = roi;
        front_right_seat_roi_override_valid_ = roi.width > 0.f && roi.height > 0.f;
    }
    void clearFrontSeatRoiNorm() {
        front_left_seat_roi_norm_override_ = cv::Rect2f();
        front_right_seat_roi_norm_override_ = cv::Rect2f();
        front_left_seat_roi_override_valid_ = false;
        front_right_seat_roi_override_valid_ = false;
    }
    void resetTemporalState() {
        reset_temporal_state_requested_ = true;
    }
    void setBodyTypeModel(const BodyTypeModel& model) {
        bodytype_model_ = model;
    }
    const BodyTypeModel& bodyTypeModel() const {
        return bodytype_model_;
    }

    // Run on aligned color + optional depth (16UC1 aligned).
    bool run(const cv::Mat& bgr, const cv::Mat& depth_measured, const cv::Mat& ir_raw,
             std::vector<PersonResult>& out_results);

private:
    Config cfg_;
    bool det_loaded_{false};
    bool belt_loaded_{false};
    bool babyseat_dir_loaded_{false};
    bool age_gender_loaded_{false};
    bool pose_loaded_{false};

    // caches
    std::vector<std::string> det_labels_;
    std::vector<std::string> belt_labels_;
    std::vector<std::string> babyseat_dir_labels_;
    std::vector<std::string> age_labels_;
    std::vector<std::string> gender_labels_;
    std::vector<cv::Point2f> dashboard_roi_polygon_norm_override_;
    cv::Rect2f front_left_seat_roi_norm_override_;
    cv::Rect2f front_right_seat_roi_norm_override_;
    bool front_left_seat_roi_override_valid_{false};
    bool front_right_seat_roi_override_valid_{false};
    bool reset_temporal_state_requested_{false};
    ExperimentSchedule experiment_schedule_;

    // Temporal tracking state (P1二: 全局状态消除 — previously thread_local globals)
    std::vector<BehaviorTrackState> behavior_tracks_;
    int behavior_frame_id_{0};
    int behavior_next_track_id_{0};
    std::vector<MetricTrackState> metric_tracks_;
    int metric_frame_id_{0};
    int metric_next_track_id_{0};

    // Per-pipeline configs (P2三: 配置管理统一 — loaded once in load(), not every frame)
    BehaviorOnnxConfig behavior_cfg_base_;
    SeatFilterConfig seat_filter_cfg_;
    HeightOnnxConfig height_cfg_;
    BodyTypeModel bodytype_model_;
    std::map<std::string, BodyTypeTemporalSmoother> bodytype_smoothers_;
    MetricSmoothConfig metric_cfg_;
    bool run_cfg_logged_{false};
    unsigned long long debug_frame_seq_{0};

    // Persistent worker thread for mono inference (avoids TLS session reload per frame)
    struct MonoTask {
        std::function<void()> func;  // the work to execute
    };
    struct MonoResult {
        bool ok{false};
        cv::Mat depth_raw;
    };
    void mono_worker_loop();
    std::thread mono_worker_;
    std::mutex mono_mu_;
    std::condition_variable mono_cv_ready_;   // signals: task available
    std::condition_variable mono_cv_done_;    // signals: result ready
    bool mono_has_task_{false};
    bool mono_done_{false};
    bool mono_shutdown_{false};
    bool mono_faulted_{false};
    bool mono_fault_logged_{false};
    std::string mono_debug_stage_{"idle"};
    MonoTask mono_task_;
    MonoResult mono_result_;
    cv::Mat mono_cached_depth_est_;
    float mono_cached_scale_{1.f};
    float mono_cached_shift_{0.f};
    bool mono_cached_valid_{false};

    // Persistent front-seat workers keep per-thread model sessions alive so
    // front-left / front-right processing can run concurrently each frame.
    struct SeatTask {
        std::function<void()> func;
    };
    struct SeatWorker {
        std::thread thread;
        std::mutex mu;
        std::condition_variable cv_ready;
        std::condition_variable cv_done;
        bool has_task{false};
        bool done{false};
        bool shutdown{false};
        std::string debug_stage{"idle"};
        SeatTask task;
    };
    void seat_worker_loop(size_t idx);
    void seat_face_worker_loop(size_t idx);
    std::array<SeatWorker, 2> seat_workers_;
    std::array<SeatWorker, 2> seat_face_workers_;
};
