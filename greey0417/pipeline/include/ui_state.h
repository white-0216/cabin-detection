#pragma once

#include <string>
#include <vector>
#include <deque>
#include <map>
#include <opencv2/opencv.hpp>
#include "detection.h"
#include "height_estimate.h"

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct UiStabilityConfig {
    int present_confirm_frames{2};
    int present_release_frames{5};
    int field_confirm_frames{2};
    int field_release_frames{5};
    int abnormal_release_frames{4};
    int height_release_frames{10};
    int belt_vote_window_frames{7};
    int age_vote_window_frames{7};
    int gender_vote_window_frames{7};
    float candidate_iou_bonus{0.35f};
    float age_prob_min{0.9f};
    float gender_prob_min{0.8f};
    float belt_vote_min_share{0.55f};
    float age_vote_min_share{0.55f};
    float gender_vote_min_share{0.55f};
    float babyseat_dir_prob_min{0.35f};
    float height_conf_min{0.15f};
    int bodytype_min_raw_features{3};
    float height_alpha{0.35f};
    float height_max_step_mm{80.f};
};

// ---------------------------------------------------------------------------
// Stable field types
// ---------------------------------------------------------------------------

struct UiStableDiscreteField {
    std::string value;
    std::string pending_value;
    int pending_hits{0};
    int missing_frames{0};
};

struct UiVoteSample {
    std::string value;
    float weight{0.f};
    int frame_idx{-1};
};

struct UiStableVoteField {
    std::string value;
    std::deque<UiVoteSample> samples;
};

struct UiStableHeightField {
    bool has_value{false};
    float mm{-1.f};
    float conf{0.f};
    std::string src;
    int missing_frames{0};
};

struct UiStableSlotState {
    bool present{false};
    int seen_frames{0};
    int miss_frames{0};
    cv::Rect bbox;
    bool has_bbox{false};

    UiStableVoteField age;
    UiStableVoteField gender;
    UiStableVoteField belt;
    UiStableDiscreteField babyseat_dir;
    UiStableDiscreteField abnormal_type;
    UiStableDiscreteField bodytype;
    UiStableHeightField height;

    bool abnormal{false};
    int abnormal_seen_frames{0};
    int abnormal_miss_frames{0};
    float bodytype_conf{0.f};
    std::string bodytype_src;
    int bodytype_valid_features{0};
};

struct UiStablePublishState {
    UiStableSlotState driver;
    UiStableSlotState codriver;
    UiStableSlotState codriver_babyseat;
};

// ---------------------------------------------------------------------------
// Summary types (input side, per-frame)
// ---------------------------------------------------------------------------

struct UiSeatSummary {
    const PersonResult* passenger{nullptr};
    const PersonResult* babyseat{nullptr};
    int passenger_count{0};
    int babyseat_count{0};
};

struct UiCabinSummary {
    UiSeatSummary driver;
    UiSeatSummary codriver;
    int rear_passenger_count{0};
    int rear_babyseat_count{0};
};

// ---------------------------------------------------------------------------
// UiStateManager
// ---------------------------------------------------------------------------

class UiStateManager {
public:
    UiStateManager() = default;

    // Reset all slot state (e.g. after dashboard ROI re-selection).
    void reset();

    // Update stability state and build+return the JSON string.
    std::string update(int frame_idx, const std::vector<PersonResult>& results);

    // Update state + write JSON to file atomically; returns true on success.
    bool writeStateFile(const std::string& path,
                        int frame_idx,
                        const std::vector<PersonResult>& results);

    // Read-only access to current publish state (for tests).
    const UiStablePublishState& state() const { return state_; }

private:
    UiStabilityConfig cfg_;
    UiStablePublishState state_;

    // ---- field clear helpers ----
    static void clearDiscreteField(UiStableDiscreteField& field);
    static void clearVoteField(UiStableVoteField& field);
    static void clearHeightField(UiStableHeightField& field);
    static void clearSlotFields(UiStableSlotState& slot);
    static void clearSlot(UiStableSlotState& slot);

    // ---- geometry ----
    static float rectIou(const cv::Rect& a, const cv::Rect& b);
    float candidateScore(const PersonResult& result, const cv::Rect* stable_bbox) const;
    bool isBetterCandidate(const PersonResult& lhs,
                           const PersonResult* rhs,
                           const cv::Rect* stable_bbox = nullptr) const;

    // ---- field update helpers ----
    void updateDiscreteField(UiStableDiscreteField& field,
                             const std::string& raw_value,
                             bool valid,
                             int frame_idx);
    void updateVoteField(UiStableVoteField& field,
                         const std::string& raw_value,
                         float raw_prob,
                         bool valid,
                         int frame_idx,
                         int window_frames,
                         float min_share);
    void updateHeightField(UiStableHeightField& field,
                           float raw_mm,
                           float raw_conf,
                           const char* raw_src,
                           bool valid,
                           int frame_idx);
    void updateStableBool(bool& published,
                          int& seen_frames,
                          int& miss_frames,
                          bool raw_value,
                          int frame_idx,
                          int confirm_frames,
                          int release_frames);
    bool updatePresence(UiStableSlotState& slot,
                        bool raw_present,
                        const cv::Rect& raw_bbox,
                        int frame_idx);

    // ---- slot update ----
    void updatePassengerSlot(UiStableSlotState& slot,
                             const PersonResult* current,
                             int frame_idx,
                             bool track_abnormal);
    void updateBabyseatSlot(UiStableSlotState& slot,
                            const PersonResult* current,
                            int frame_idx);

    // ---- cabin summary ----
    UiCabinSummary buildCabinSummary(const std::vector<PersonResult>& results) const;

    // ---- JSON helpers (static, no state dependency) ----
    static bool isValidMm(float v);
    static bool selectPreferredHeightLocal(const PersonResult& r,
                                           float& out_height_mm,
                                           float& out_conf,
                                           const char*& out_src);
    static std::string normalizeLabelKey(const std::string& label);
    static bool isPassengerLikeResult(const PersonResult& r);
    static bool isBabyseatLikeResult(const PersonResult& r);
    static std::string mapBeltStatusForUi(const std::string& belt_label);
    static std::string mapBabyseatDirForUi(const std::string& babyseat_dir_label);
    static std::string abnormalTypeForUi(const PersonResult* r);
    static std::string jsonEscape(const std::string& s);
    static std::string jsonStringOrNull(const std::string& value);
    static std::string jsonIntOrNull(float value);
    static std::string jsonFloatOrNull(float value);
    static std::string jsonBool(bool value);
};
