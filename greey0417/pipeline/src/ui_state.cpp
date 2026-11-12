#include "ui_state.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

bool isKnownBodytypeLabelForUi(const std::string& label) {
    return label == "P5" || label == "P50" || label == "P95";
}

}  // namespace

// ---------------------------------------------------------------------------
// Static helpers — no state dependency
// ---------------------------------------------------------------------------

bool UiStateManager::isValidMm(float v) {
    return std::isfinite(v) && v > 1e-3f;
}

bool UiStateManager::selectPreferredHeightLocal(const PersonResult& r,
                                                float& out_height_mm,
                                                float& out_conf,
                                                const char*& out_src) {
    out_height_mm = -1.f;
    out_conf = 0.f;
    out_src = "none";
    if (isValidMm(r.height_mm_est)) {
        out_height_mm = r.height_mm_est;
        out_conf = std::clamp(r.height_conf_est, 0.f, 1.f);
        out_src = "est";
        return true;
    }
    if (isValidMm(r.height_mm)) {
        out_height_mm = r.height_mm;
        out_conf = std::clamp(r.height_conf, 0.f, 1.f);
        out_src = "meas";
        return true;
    }
    return false;
}

std::string UiStateManager::normalizeLabelKey(const std::string& label) {
    std::string key;
    key.reserve(label.size());
    for (unsigned char ch : label) {
        if (std::isalnum(ch)) {
            key.push_back(static_cast<char>(std::tolower(ch)));
        }
    }
    return key;
}

bool UiStateManager::isPassengerLikeResult(const PersonResult& r) {
    const std::string key = normalizeLabelKey(r.det_label);
    if (key == "person" || key == "passenger" || key == "occupant" ||
        key == "pedestrian" || key == "human" || key == "people") {
        return true;
    }
    return !r.belt_label.empty() || !r.age_label.empty() || !r.gender_label.empty() || !r.kps2d.empty();
}

bool UiStateManager::isBabyseatLikeResult(const PersonResult& r) {
    const std::string key = normalizeLabelKey(r.det_label);
    if (key == "babyseat" || key == "childseat" || key == "childcarrier" || key == "safetyseat") {
        return true;
    }
    return !r.babyseat_dir_label.empty();
}

std::string UiStateManager::mapBeltStatusForUi(const std::string& belt_label) {
    const std::string key = normalizeLabelKey(belt_label);
    if (key.empty()) return "unknown";
    if (key == "belt" || key == "fastened" || key == "buckled") return "fastened";
    if (key == "nobelt" || key == "unfastened" || key == "unbuckled") return "unfastened";
    if (key == "waistonly" || key == "laponly") return "waist_only";
    if (key == "rearonly") return "rear_only";
    return belt_label;
}

std::string UiStateManager::mapBabyseatDirForUi(const std::string& babyseat_dir_label) {
    const std::string key = normalizeLabelKey(babyseat_dir_label);
    if (key.empty()) return "";
    if (key == "forward") return "前向";
    if (key == "back" || key == "backward" || key == "rearward") return "后向";
    return babyseat_dir_label;
}

std::string UiStateManager::abnormalTypeForUi(const PersonResult* r) {
    if (!r) return "";
    if (r->foot_on_dashboard && r->head_near_dashboard) return "foot_and_head";
    if (r->foot_on_dashboard) return "foot_on_dashboard";
    if (r->head_near_dashboard) return "head_near_dashboard";
    return "";
}

std::string UiStateManager::jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char ch : s) {
        switch (ch) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (ch < 0x20) {
                    out += ' ';
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

std::string UiStateManager::jsonStringOrNull(const std::string& value) {
    if (value.empty()) return "null";
    return "\"" + jsonEscape(value) + "\"";
}

std::string UiStateManager::jsonIntOrNull(float value) {
    if (!std::isfinite(value) || value <= 0.f) return "null";
    return std::to_string(static_cast<int>(std::lround(value)));
}

std::string UiStateManager::jsonFloatOrNull(float value) {
    if (!std::isfinite(value) || value <= 0.f) return "null";
    return cv::format("%.4f", value);
}

std::string UiStateManager::jsonBool(bool value) {
    return value ? "true" : "false";
}

// ---------------------------------------------------------------------------
// Field clear helpers
// ---------------------------------------------------------------------------

void UiStateManager::clearDiscreteField(UiStableDiscreteField& field) {
    field.value.clear();
    field.pending_value.clear();
    field.pending_hits = 0;
    field.missing_frames = 0;
}

void UiStateManager::clearVoteField(UiStableVoteField& field) {
    field.value.clear();
    field.samples.clear();
}

void UiStateManager::clearHeightField(UiStableHeightField& field) {
    field.has_value = false;
    field.mm = -1.f;
    field.conf = 0.f;
    field.src.clear();
    field.missing_frames = 0;
}

void UiStateManager::clearSlotFields(UiStableSlotState& slot) {
    clearVoteField(slot.age);
    clearVoteField(slot.gender);
    clearVoteField(slot.belt);
    clearDiscreteField(slot.babyseat_dir);
    clearDiscreteField(slot.abnormal_type);
    clearDiscreteField(slot.bodytype);
    clearHeightField(slot.height);
    slot.abnormal = false;
    slot.abnormal_seen_frames = 0;
    slot.abnormal_miss_frames = 0;
    slot.bodytype_conf = 0.f;
    slot.bodytype_src.clear();
    slot.bodytype_valid_features = 0;
}

void UiStateManager::clearSlot(UiStableSlotState& slot) {
    slot.present = false;
    slot.seen_frames = 0;
    slot.miss_frames = 0;
    slot.bbox = cv::Rect();
    slot.has_bbox = false;
    clearSlotFields(slot);
}

// ---------------------------------------------------------------------------
// Public: reset
// ---------------------------------------------------------------------------

void UiStateManager::reset() {
    clearSlot(state_.driver);
    clearSlot(state_.codriver);
    clearSlot(state_.codriver_babyseat);
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

float UiStateManager::rectIou(const cv::Rect& a, const cv::Rect& b) {
    const cv::Rect inter = a & b;
    if (inter.area() <= 0) return 0.f;
    const float union_area = static_cast<float>(a.area() + b.area() - inter.area());
    if (union_area <= 1e-6f) return 0.f;
    return static_cast<float>(inter.area()) / union_area;
}

float UiStateManager::candidateScore(const PersonResult& result, const cv::Rect* stable_bbox) const {
    float score = result.det.score;
    if (stable_bbox && stable_bbox->area() > 0) {
        score += cfg_.candidate_iou_bonus * rectIou(result.det.bbox, *stable_bbox);
    }
    if (!result.has_face) return score;
    return score + 0.01f;
}

bool UiStateManager::isBetterCandidate(const PersonResult& lhs,
                                        const PersonResult* rhs,
                                        const cv::Rect* stable_bbox) const {
    if (!rhs) return true;
    const float lhs_score = candidateScore(lhs, stable_bbox);
    const float rhs_score = candidateScore(*rhs, stable_bbox);
    if (std::abs(lhs_score - rhs_score) > 1e-6f) return lhs_score > rhs_score;
    return lhs.det.bbox.area() > rhs->det.bbox.area();
}

// ---------------------------------------------------------------------------
// Field update helpers
// ---------------------------------------------------------------------------

void UiStateManager::updateDiscreteField(UiStableDiscreteField& field,
                                          const std::string& raw_value,
                                          bool valid,
                                          int frame_idx) {
    if (!valid || raw_value.empty()) {
        field.pending_value.clear();
        field.pending_hits = 0;
        if (!field.value.empty()) {
            ++field.missing_frames;
            if (field.missing_frames >= cfg_.field_release_frames) {
                clearDiscreteField(field);
            }
        }
        return;
    }

    field.missing_frames = 0;
    if (field.value.empty()) {
        field.value = raw_value;
        return;
    }
    if (field.value == raw_value) {
        field.pending_value.clear();
        field.pending_hits = 0;
        return;
    }
    if (frame_idx <= 0) {
        field.value = raw_value;
        field.pending_value.clear();
        field.pending_hits = 0;
        return;
    }
    if (field.pending_value == raw_value) {
        ++field.pending_hits;
    } else {
        field.pending_value = raw_value;
        field.pending_hits = 1;
    }
    if (field.pending_hits >= cfg_.field_confirm_frames) {
        field.value = raw_value;
        field.pending_value.clear();
        field.pending_hits = 0;
    }
}

void UiStateManager::updateVoteField(UiStableVoteField& field,
                                      const std::string& raw_value,
                                      float raw_prob,
                                      bool valid,
                                      int frame_idx,
                                      int window_frames,
                                      float min_share) {
    window_frames = std::max(1, window_frames);
    min_share = std::clamp(min_share, 0.f, 1.f);
    const int min_frame_idx = frame_idx - window_frames + 1;
    while (!field.samples.empty() && field.samples.front().frame_idx < min_frame_idx) {
        field.samples.pop_front();
    }

    if (valid && !raw_value.empty()) {
        UiVoteSample sample;
        sample.value = raw_value;
        sample.weight = (raw_prob > 0.f) ? std::clamp(raw_prob, 0.f, 1.f) : 1.f;
        sample.frame_idx = frame_idx;
        field.samples.push_back(sample);
    }

    if (field.samples.empty()) {
        return;
    }

    struct VoteTally {
        float weight{0.f};
        int hits{0};
        int last_frame{-1};
    };
    std::map<std::string, VoteTally> tallies;
    float total_weight = 0.f;
    for (const auto& sample : field.samples) {
        auto& tally = tallies[sample.value];
        tally.weight += sample.weight;
        tally.hits += 1;
        tally.last_frame = std::max(tally.last_frame, sample.frame_idx);
        total_weight += sample.weight;
    }

    std::string best_label;
    VoteTally best_tally;
    for (const auto& kv : tallies) {
        const auto& label = kv.first;
        const auto& tally = kv.second;
        if (best_label.empty() ||
            tally.weight > best_tally.weight + 1e-6f ||
            (std::abs(tally.weight - best_tally.weight) <= 1e-6f && tally.hits > best_tally.hits) ||
            (std::abs(tally.weight - best_tally.weight) <= 1e-6f && tally.hits == best_tally.hits &&
             tally.last_frame > best_tally.last_frame)) {
            best_label = label;
            best_tally = tally;
        }
    }

    if (best_label.empty()) {
        return;
    }
    if (field.value.empty()) {
        field.value = best_label;
        return;
    }
    if (best_label == field.value) {
        field.value = best_label;
        return;
    }

    const float best_share = (total_weight > 1e-6f) ? (best_tally.weight / total_weight) : 0.f;
    if (best_share >= min_share) {
        field.value = best_label;
    }
}

void UiStateManager::updateHeightField(UiStableHeightField& field,
                                        float raw_mm,
                                        float raw_conf,
                                        const char* raw_src,
                                        bool valid,
                                        int frame_idx) {
    if (!valid) {
        if (field.has_value) {
            ++field.missing_frames;
            if (field.missing_frames >= cfg_.height_release_frames) {
                clearHeightField(field);
            }
        }
        return;
    }

    field.missing_frames = 0;
    raw_conf = std::clamp(raw_conf, 0.f, 1.f);
    const std::string src = raw_src ? raw_src : "";
    if (!field.has_value || frame_idx <= 0) {
        field.has_value = true;
        field.mm = raw_mm;
        field.conf = raw_conf;
        field.src = src;
        return;
    }

    float candidate = raw_mm;
    const float delta = candidate - field.mm;
    if (std::abs(delta) > cfg_.height_max_step_mm) {
        candidate = field.mm + std::copysign(cfg_.height_max_step_mm, delta);
    }
    field.mm = field.mm * (1.f - cfg_.height_alpha) + candidate * cfg_.height_alpha;
    field.conf = raw_conf;
    field.src = src;
}

void UiStateManager::updateStableBool(bool& published,
                                       int& seen_frames,
                                       int& miss_frames,
                                       bool raw_value,
                                       int frame_idx,
                                       int confirm_frames,
                                       int release_frames) {
    if (raw_value) {
        miss_frames = 0;
        if (!published) {
            ++seen_frames;
            if (frame_idx <= 0 || seen_frames >= confirm_frames) {
                published = true;
            }
        } else {
            seen_frames = confirm_frames;
        }
        return;
    }

    seen_frames = 0;
    if (!published) {
        miss_frames = 0;
        return;
    }
    ++miss_frames;
    if (miss_frames >= release_frames) {
        published = false;
        miss_frames = 0;
    }
}

bool UiStateManager::updatePresence(UiStableSlotState& slot,
                                     bool raw_present,
                                     const cv::Rect& raw_bbox,
                                     int frame_idx) {
    if (raw_present) {
        slot.miss_frames = 0;
        if (!slot.present) {
            ++slot.seen_frames;
            if (frame_idx <= 0 || slot.seen_frames >= cfg_.present_confirm_frames) {
                slot.present = true;
            }
        } else {
            slot.seen_frames = cfg_.present_confirm_frames;
        }
        if (raw_bbox.area() > 0) {
            slot.bbox = raw_bbox;
            slot.has_bbox = true;
        }
        return slot.present;
    }

    slot.seen_frames = 0;
    if (!slot.present) {
        slot.miss_frames = 0;
        return false;
    }
    ++slot.miss_frames;
    if (slot.miss_frames >= cfg_.present_release_frames) {
        clearSlot(slot);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Slot update
// ---------------------------------------------------------------------------

void UiStateManager::updatePassengerSlot(UiStableSlotState& slot,
                                          const PersonResult* current,
                                          int frame_idx,
                                          bool track_abnormal) {
    const cv::Rect prev_bbox = slot.bbox;
    const bool prev_has_bbox = slot.has_bbox;
    const bool raw_present = current != nullptr;
    const cv::Rect raw_bbox = current ? current->det.bbox : cv::Rect();
    if (!updatePresence(slot, raw_present, raw_bbox, frame_idx)) {
        return;
    }

    if (!slot.present) {
        return;
    }

    const bool seat_jump = current && prev_has_bbox && prev_bbox.area() > 0 && raw_bbox.area() > 0 &&
        frame_idx > 0 && rectIou(prev_bbox, raw_bbox) < 0.10f;
    if (seat_jump) {
        clearVoteField(slot.age);
        clearVoteField(slot.gender);
        clearVoteField(slot.belt);
        clearDiscreteField(slot.bodytype);
        slot.bodytype_conf = 0.f;
        slot.bodytype_src.clear();
        slot.bodytype_valid_features = 0;
    }

    if (current) {
        const bool has_belt = !current->belt_label.empty();
        const std::string belt = has_belt ? mapBeltStatusForUi(current->belt_label) : "";
        updateVoteField(slot.belt, belt, current->belt_prob, has_belt, frame_idx,
                        cfg_.belt_vote_window_frames, cfg_.belt_vote_min_share);

        const bool has_age = !current->age_label.empty() &&
            (current->age_prob <= 0.f || current->age_prob >= cfg_.age_prob_min);
        updateVoteField(slot.age, current->age_label, current->age_prob, has_age, frame_idx,
                        cfg_.age_vote_window_frames, cfg_.age_vote_min_share);

        const bool has_gender = !current->gender_label.empty() &&
            (current->gender_prob <= 0.f || current->gender_prob >= cfg_.gender_prob_min);
        updateVoteField(slot.gender, current->gender_label, current->gender_prob, has_gender, frame_idx,
                        cfg_.gender_vote_window_frames, cfg_.gender_vote_min_share);

        const bool has_bodytype =
            isKnownBodytypeLabelForUi(current->bodytype_label) &&
            current->bodytype_raw_valid_features >= cfg_.bodytype_min_raw_features;
        if (has_bodytype) {
            updateDiscreteField(slot.bodytype, current->bodytype_label, true, frame_idx);
            slot.bodytype_conf = std::clamp(current->bodytype_conf, 0.f, 1.f);
            slot.bodytype_src = current->bodytype_src;
            slot.bodytype_valid_features = current->bodytype_valid_features;
        }

        float best_height_mm = -1.f;
        float best_height_conf = 0.f;
        const char* best_height_src = "none";
        const bool has_height = selectPreferredHeightLocal(*current, best_height_mm, best_height_conf, best_height_src) &&
            best_height_conf >= cfg_.height_conf_min;
        updateHeightField(slot.height, best_height_mm, best_height_conf, best_height_src,
                          has_height, frame_idx);
    } else {
        updateVoteField(slot.belt, "", 0.f, false, frame_idx,
                        cfg_.belt_vote_window_frames, cfg_.belt_vote_min_share);
        updateVoteField(slot.age, "", 0.f, false, frame_idx,
                        cfg_.age_vote_window_frames, cfg_.age_vote_min_share);
        updateVoteField(slot.gender, "", 0.f, false, frame_idx,
                        cfg_.gender_vote_window_frames, cfg_.gender_vote_min_share);
        updateDiscreteField(slot.bodytype, "", false, frame_idx);
        if (slot.bodytype.value.empty()) {
            slot.bodytype_conf = 0.f;
            slot.bodytype_src.clear();
            slot.bodytype_valid_features = 0;
        }
        updateHeightField(slot.height, -1.f, 0.f, "", false, frame_idx);
    }

    if (!track_abnormal) {
        slot.abnormal = false;
        slot.abnormal_seen_frames = 0;
        slot.abnormal_miss_frames = 0;
        clearDiscreteField(slot.abnormal_type);
        return;
    }

    const bool raw_abnormal = current && (current->foot_on_dashboard || current->head_near_dashboard);
    updateStableBool(slot.abnormal,
                     slot.abnormal_seen_frames,
                     slot.abnormal_miss_frames,
                     raw_abnormal,
                     frame_idx,
                     1,
                     cfg_.abnormal_release_frames);
    if (raw_abnormal) {
        updateDiscreteField(slot.abnormal_type, abnormalTypeForUi(current), true, frame_idx);
    } else if (!slot.abnormal) {
        updateDiscreteField(slot.abnormal_type, "", false, frame_idx);
    }
}

void UiStateManager::updateBabyseatSlot(UiStableSlotState& slot,
                                         const PersonResult* current,
                                         int frame_idx) {
    const bool raw_present = current != nullptr;
    const cv::Rect raw_bbox = current ? current->det.bbox : cv::Rect();
    if (!updatePresence(slot, raw_present, raw_bbox, frame_idx)) {
        return;
    }

    if (!slot.present) {
        return;
    }

    if (current) {
        const std::string dir_label = mapBabyseatDirForUi(current->babyseat_dir_label);
        const bool has_dir = !dir_label.empty() &&
            (current->babyseat_dir_prob <= 0.f ||
             current->babyseat_dir_prob >= cfg_.babyseat_dir_prob_min);
        updateDiscreteField(slot.babyseat_dir, dir_label, has_dir, frame_idx);
    } else {
        updateDiscreteField(slot.babyseat_dir, "", false, frame_idx);
    }
}

// ---------------------------------------------------------------------------
// Cabin summary
// ---------------------------------------------------------------------------

UiCabinSummary UiStateManager::buildCabinSummary(const std::vector<PersonResult>& results) const {
    UiCabinSummary summary;
    for (const auto& r : results) {
        const std::string seat = normalizeLabelKey(r.seat_region);
        const bool is_passenger = isPassengerLikeResult(r);
        const bool is_babyseat = isBabyseatLikeResult(r);

        if (seat == "frontleft") {
            if (is_passenger) {
                ++summary.driver.passenger_count;
                const cv::Rect* stable_bbox =
                    state_.driver.has_bbox ? &state_.driver.bbox : nullptr;
                if (isBetterCandidate(r, summary.driver.passenger, stable_bbox)) {
                    summary.driver.passenger = &r;
                }
            }
        } else if (seat == "frontright") {
            if (is_passenger) {
                ++summary.codriver.passenger_count;
                const cv::Rect* stable_bbox =
                    state_.codriver.has_bbox ? &state_.codriver.bbox : nullptr;
                if (isBetterCandidate(r, summary.codriver.passenger, stable_bbox)) {
                    summary.codriver.passenger = &r;
                }
            }
            if (is_babyseat) {
                ++summary.codriver.babyseat_count;
                const cv::Rect* stable_bbox =
                    state_.codriver_babyseat.has_bbox ? &state_.codriver_babyseat.bbox : nullptr;
                if (isBetterCandidate(r, summary.codriver.babyseat, stable_bbox)) {
                    summary.codriver.babyseat = &r;
                }
            }
        } else if (seat == "rear") {
            if (is_passenger) ++summary.rear_passenger_count;
            if (is_babyseat) ++summary.rear_babyseat_count;
        }
    }
    return summary;
}

// ---------------------------------------------------------------------------
// Public: update — returns JSON string
// ---------------------------------------------------------------------------

std::string UiStateManager::update(int frame_idx, const std::vector<PersonResult>& results) {
    if (frame_idx < 0) {
        reset();
    }

    const UiCabinSummary summary = buildCabinSummary(results);
    updatePassengerSlot(state_.driver, summary.driver.passenger, frame_idx, false);
    updatePassengerSlot(state_.codriver, summary.codriver.passenger, frame_idx, true);
    updateBabyseatSlot(state_.codriver_babyseat, summary.codriver.babyseat, frame_idx);

    const UiStableSlotState& driver           = state_.driver;
    const UiStableSlotState& codriver         = state_.codriver;
    const UiStableSlotState& codriver_babyseat = state_.codriver_babyseat;

    std::string json;
    json.reserve(1024);
    json += "{\n";
    json += "  \"frame_id\": " + std::to_string(frame_idx) + ",\n";
    json += "  \"target_count\": " + std::to_string(results.size()) + ",\n";
    json += "  \"driver_present\": " + jsonBool(driver.present) + ",\n";
    json += "  \"driver_age\": " +
        jsonStringOrNull(driver.present ? (driver.age.value.empty() ? "unknown" : driver.age.value) : "unknown") + ",\n";
    json += "  \"driver_gender\": " +
        jsonStringOrNull(driver.present ? (driver.gender.value.empty() ? "unknown" : driver.gender.value) : "unknown") + ",\n";
    json += "  \"driver_belt_status\": " +
        jsonStringOrNull(driver.present ? (driver.belt.value.empty() ? "unknown" : driver.belt.value) : "unknown") + ",\n";
    json += "  \"driver_height_mm\": " +
        jsonIntOrNull((driver.present && driver.height.has_value) ? driver.height.mm : -1.f) + ",\n";
    json += "  \"driver_height_conf\": " +
        jsonFloatOrNull((driver.present && driver.height.has_value) ? driver.height.conf : 0.f) + ",\n";
    json += "  \"driver_height_src\": " +
        jsonStringOrNull((driver.present && driver.height.has_value) ? driver.height.src : "") + ",\n";
    json += "  \"driver_bodytype_label\": " +
        jsonStringOrNull(driver.present ? (driver.bodytype.value.empty() ? "unknown" : driver.bodytype.value) : "unknown") + ",\n";
    json += "  \"driver_bodytype_conf\": " +
        jsonFloatOrNull(driver.present ? driver.bodytype_conf : 0.f) + ",\n";
    json += "  \"driver_bodytype_src\": " +
        jsonStringOrNull(driver.present ? driver.bodytype_src : "") + ",\n";
    json += "  \"driver_bodytype_features\": " +
        std::to_string(driver.present ? driver.bodytype_valid_features : 0) + ",\n";
    json += "  \"codriver_present\": " + jsonBool(codriver.present) + ",\n";
    json += "  \"codriver_age\": " +
        jsonStringOrNull(codriver.present ? (codriver.age.value.empty() ? "unknown" : codriver.age.value) : "unknown") + ",\n";
    json += "  \"codriver_gender\": " +
        jsonStringOrNull(codriver.present ? (codriver.gender.value.empty() ? "unknown" : codriver.gender.value) : "unknown") + ",\n";
    json += "  \"codriver_belt_status\": " +
        jsonStringOrNull(codriver.present ? (codriver.belt.value.empty() ? "unknown" : codriver.belt.value) : "unknown") + ",\n";
    json += "  \"codriver_abnormal\": " + jsonBool(codriver.present && codriver.abnormal) + ",\n";
    json += "  \"codriver_abnormal_type\": " +
        jsonStringOrNull((codriver.present && codriver.abnormal) ? codriver.abnormal_type.value : "") + ",\n";
    json += "  \"codriver_height_mm\": " +
        jsonIntOrNull((codriver.present && codriver.height.has_value) ? codriver.height.mm : -1.f) + ",\n";
    json += "  \"codriver_height_conf\": " +
        jsonFloatOrNull((codriver.present && codriver.height.has_value) ? codriver.height.conf : 0.f) + ",\n";
    json += "  \"codriver_height_src\": " +
        jsonStringOrNull((codriver.present && codriver.height.has_value) ? codriver.height.src : "") + ",\n";
    json += "  \"codriver_bodytype_label\": " +
        jsonStringOrNull(codriver.present ? (codriver.bodytype.value.empty() ? "unknown" : codriver.bodytype.value) : "unknown") + ",\n";
    json += "  \"codriver_bodytype_conf\": " +
        jsonFloatOrNull(codriver.present ? codriver.bodytype_conf : 0.f) + ",\n";
    json += "  \"codriver_bodytype_src\": " +
        jsonStringOrNull(codriver.present ? codriver.bodytype_src : "") + ",\n";
    json += "  \"codriver_bodytype_features\": " +
        std::to_string(codriver.present ? codriver.bodytype_valid_features : 0) + ",\n";
    json += "  \"codriver_babyseat_present\": " + jsonBool(codriver_babyseat.present) + ",\n";
    json += "  \"codriver_babyseat_dir\": " +
        jsonStringOrNull(codriver_babyseat.present ? codriver_babyseat.babyseat_dir.value : "") + ",\n";
    json += "  \"rear_passenger_count\": " + std::to_string(summary.rear_passenger_count) + ",\n";
    json += "  \"rear_babyseat_count\": " + std::to_string(summary.rear_babyseat_count) + "\n";
    json += "}\n";
    return json;
}

// ---------------------------------------------------------------------------
// Public: writeStateFile
// ---------------------------------------------------------------------------

bool UiStateManager::writeStateFile(const std::string& path,
                                     int frame_idx,
                                     const std::vector<PersonResult>& results) {
    if (path.empty()) return true;

    std::error_code ec;
    std::filesystem::path out_path(path);
    if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path(), ec);
    }

    const std::string json = update(frame_idx, results);
    const std::filesystem::path tmp_path = out_path.string() + ".tmp";

    {
        std::ofstream ofs(tmp_path, std::ios::out | std::ios::trunc);
        if (!ofs.is_open()) {
            std::cerr << "failed to open ui state file: " << tmp_path << std::endl;
            return false;
        }
        ofs << json;
        if (!ofs.good()) {
            std::cerr << "failed to write ui state file: " << tmp_path << std::endl;
            return false;
        }
    }

    std::filesystem::rename(tmp_path, out_path, ec);
    if (!ec) return true;

    std::error_code remove_ec;
    std::filesystem::remove(out_path, remove_ec);
    ec.clear();
    std::filesystem::rename(tmp_path, out_path, ec);
    if (ec) {
        std::cerr << "failed to replace ui state file: " << out_path
                  << " error=" << ec.message() << std::endl;
        return false;
    }
    return true;
}
