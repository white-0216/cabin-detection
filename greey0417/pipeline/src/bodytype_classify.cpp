#include "bodytype_classify.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <utility>

namespace {

bool valid_distance(float value) {
    return std::isfinite(value) && value > 1e-3f;
}

bool find_edge(const std::vector<JointDistance>& edges, int a, int b, float& out) {
    for (const auto& edge : edges) {
        if (!edge.valid || !valid_distance(edge.dist_mm)) continue;
        const bool same_order = edge.joint_a == a && edge.joint_b == b;
        const bool reverse_order = edge.joint_a == b && edge.joint_b == a;
        if (same_order || reverse_order) {
            out = edge.dist_mm;
            return true;
        }
    }
    return false;
}

bool mean_valid(float a, bool has_a, float b, bool has_b, float& out) {
    if (has_a && has_b) {
        out = 0.5f * (a + b);
        return true;
    }
    if (has_a) {
        out = a;
        return true;
    }
    if (has_b) {
        out = b;
        return true;
    }
    return false;
}

void set_feature(BodyTypeFeatureVector& features, int idx, float value) {
    if (idx < 0 || idx >= static_cast<int>(features.values.size())) return;
    if (!std::isfinite(value) || value <= 0.f) return;
    features.values[idx] = value;
    features.valid[idx] = 1;
    ++features.valid_count;
}

std::vector<std::string> read_string_sequence(const cv::FileNode& node) {
    std::vector<std::string> values;
    if (!node.isSeq()) return values;
    for (auto it = node.begin(); it != node.end(); ++it) {
        values.push_back(static_cast<std::string>(*it));
    }
    return values;
}

std::vector<std::vector<float>> mat_to_rows(const cv::Mat& mat) {
    std::vector<std::vector<float>> rows;
    if (mat.empty()) return rows;
    cv::Mat f32;
    mat.convertTo(f32, CV_32F);
    rows.reserve(f32.rows);
    for (int r = 0; r < f32.rows; ++r) {
        std::vector<float> row;
        row.reserve(f32.cols);
        for (int c = 0; c < f32.cols; ++c) {
            row.push_back(f32.at<float>(r, c));
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

std::vector<float> mat_to_vector(const cv::Mat& mat) {
    std::vector<float> values;
    if (mat.empty()) return values;
    cv::Mat f32;
    mat.reshape(1, 1).convertTo(f32, CV_32F);
    values.reserve(f32.cols);
    for (int c = 0; c < f32.cols; ++c) {
        values.push_back(f32.at<float>(0, c));
    }
    return values;
}

bool model_shape_ok(const BodyTypeModel& model) {
    const size_t feature_count = default_bodytype_feature_names().size();
    if (!model.loaded || model.labels.empty() || model.prototypes.empty()) return false;
    if (model.feature_scales.size() != feature_count) return false;
    if (!model.feature_value_scales.empty() && model.feature_value_scales.size() != feature_count) return false;
    if (model.prototypes.size() != model.labels.size()) return false;
    for (const auto& row : model.prototypes) {
        if (row.size() != feature_count) return false;
    }
    for (float scale : model.feature_scales) {
        if (!std::isfinite(scale) || scale <= 1e-6f) return false;
    }
    for (float scale : model.feature_value_scales) {
        if (!std::isfinite(scale) || scale <= 1e-6f) return false;
    }
    return true;
}

int label_index(const BodyTypeModel& model, const std::string& label) {
    for (size_t i = 0; i < model.labels.size(); ++i) {
        if (model.labels[i] == label) return static_cast<int>(i);
    }
    return -1;
}

cv::Mat rows_to_mat(const std::vector<std::vector<float>>& rows) {
    if (rows.empty()) return cv::Mat();
    const int row_count = static_cast<int>(rows.size());
    const int col_count = static_cast<int>(rows.front().size());
    cv::Mat mat(row_count, col_count, CV_32F);
    for (int r = 0; r < row_count; ++r) {
        for (int c = 0; c < col_count; ++c) {
            mat.at<float>(r, c) = rows[static_cast<size_t>(r)][static_cast<size_t>(c)];
        }
    }
    return mat;
}

cv::Mat vector_to_mat(const std::vector<float>& values) {
    if (values.empty()) return cv::Mat();
    cv::Mat mat(1, static_cast<int>(values.size()), CV_32F);
    for (int c = 0; c < mat.cols; ++c) {
        mat.at<float>(0, c) = values[static_cast<size_t>(c)];
    }
    return mat;
}

float input_value_scale(const BodyTypeModel& model, size_t idx) {
    if (idx < model.feature_value_scales.size() &&
        std::isfinite(model.feature_value_scales[idx]) &&
        model.feature_value_scales[idx] > 1e-6f) {
        return model.feature_value_scales[idx];
    }
    return 1.f;
}

const std::vector<float>& rgb_scene_feature_weights() {
    static const std::vector<float> kWeights = {
        1.00f,  // shoulder width: useful but still camera-scale dependent
        0.70f,  // hip width: often affected by seat/occlusion
        0.50f,  // upper arm: pose/keypoint dependent
        0.80f,  // torso: useful, but changes with lean/fore-aft movement
        0.02f,  // shoulder/arm ratio: very unstable in RGB mono depth
        0.02f,  // torso/arm ratio: very unstable in RGB mono depth
    };
    return kWeights;
}

void apply_feature_weights_as_scales(BodyTypeModel& model, const std::vector<float>& weights) {
    if (model.feature_scales.empty()) return;
    for (size_t j = 0; j < model.feature_scales.size() && j < weights.size(); ++j) {
        const float weight = std::clamp(weights[j], 0.01f, 10.f);
        model.feature_scales[j] = std::max(1e-6f, model.feature_scales[j] / std::sqrt(weight));
    }
}

float calibrated_feature_value(const BodyTypeFeatureVector& features,
                               const BodyTypeModel& model,
                               size_t idx) {
    if (idx >= features.values.size()) return -1.f;
    return features.values[idx] * input_value_scale(model, idx);
}

BodyTypeResult classify_one_source(const BodyTypeFeatureVector& features,
                                   const BodyTypeModel& model,
                                   const std::string& source) {
    BodyTypeResult result;
    result.source = source;
    result.valid_features = features.valid_count;
    if (!model_shape_ok(model) || features.valid_count < model.min_valid_features) {
        return result;
    }

struct Candidate {
    int idx{-1};
    float distance{std::numeric_limits<float>::infinity()};
    float scale{1.f};
};
    std::vector<Candidate> candidates;
    candidates.reserve(model.prototypes.size());
    for (size_t i = 0; i < model.prototypes.size(); ++i) {
        float sum_sq = 0.f;
        int used = 0;
        for (size_t j = 0; j < features.values.size(); ++j) {
            if (!features.valid[j]) continue;
            const float scale = std::max(model.feature_scales[j], 1e-6f);
            const float value = calibrated_feature_value(features, model, j);
            const float delta = (value - model.prototypes[i][j]) / scale;
            sum_sq += delta * delta;
            ++used;
        }
        if (used > 0) {
            candidates.push_back({static_cast<int>(i), std::sqrt(sum_sq / static_cast<float>(used)), 1.f});
        }
    }
    if (candidates.empty()) {
        return result;
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.distance < b.distance;
    });

    const Candidate& best = candidates.front();
    const float second_distance =
        candidates.size() > 1 ? candidates[1].distance : (best.distance + 1.f);
    const float margin = (second_distance > 1e-6f)
        ? (second_distance - best.distance) / second_distance
        : 0.f;
    const float valid_ratio = static_cast<float>(features.valid_count) /
        static_cast<float>(default_bodytype_feature_names().size());
    const float distance_score = 1.f / (1.f + std::max(0.f, best.distance));
    const float confidence = std::clamp(0.35f * valid_ratio + 0.40f * margin + 0.25f * distance_score,
                                        0.f,
                                        1.f);

    result.distance = best.distance;
    result.margin = margin;
    result.confidence = confidence;
    if (best.idx >= 0 && best.idx < static_cast<int>(model.labels.size()) &&
        best.distance <= model.max_distance &&
        margin >= model.unknown_margin) {
        result.label = model.labels[best.idx];
    }
    return result;
}

BodyTypeResult classify_scale_normalized_source(const BodyTypeFeatureVector& features,
                                                const BodyTypeModel& model,
                                                const std::string& source) {
    BodyTypeResult result;
    result.source = source.empty() ? source : (source + "_norm");
    result.valid_features = features.valid_count;
    if (!model_shape_ok(model) || features.valid_count < model.min_valid_features) {
        return result;
    }

    struct Candidate {
        int idx{-1};
        float distance{std::numeric_limits<float>::infinity()};
        float scale{1.f};
    };
    std::vector<Candidate> candidates;
    candidates.reserve(model.prototypes.size());
    for (size_t i = 0; i < model.prototypes.size(); ++i) {
        float numerator = 0.f;
        float denominator = 0.f;
        int length_used = 0;
        for (size_t j = 0; j < 4 && j < features.values.size(); ++j) {
            if (!features.valid[j]) continue;
            const float proto = model.prototypes[i][j];
            const float scale = std::max(model.feature_scales[j], 1e-6f);
            if (!std::isfinite(proto) || proto <= 1e-6f) continue;
            const float weight = 1.f / (scale * scale);
            const float value = calibrated_feature_value(features, model, j);
            numerator += value * proto * weight;
            denominator += proto * proto * weight;
            ++length_used;
        }
        if (length_used < 2 || denominator <= 1e-6f) continue;
        const float fit_scale = std::max(0.05f, numerator / denominator);

        float sum_sq = 0.f;
        int used = 0;
        for (size_t j = 0; j < features.values.size(); ++j) {
            if (!features.valid[j]) continue;
            float expected = model.prototypes[i][j];
            float denom = model.feature_scales[j];
            if (j < 4) {
                expected *= fit_scale;
                denom *= fit_scale;
            }
            denom = std::max(denom, 1e-6f);
            const float value = calibrated_feature_value(features, model, j);
            const float delta = (value - expected) / denom;
            sum_sq += delta * delta;
            ++used;
        }
        if (used > 0) {
            candidates.push_back({static_cast<int>(i), std::sqrt(sum_sq / static_cast<float>(used)), fit_scale});
        }
    }
    if (candidates.empty()) {
        return result;
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.distance < b.distance;
    });

    const Candidate& best = candidates.front();
    const float second_distance =
        candidates.size() > 1 ? candidates[1].distance : (best.distance + 1.f);
    const float margin = (second_distance > 1e-6f)
        ? (second_distance - best.distance) / second_distance
        : 0.f;
    const float valid_ratio = static_cast<float>(features.valid_count) /
        static_cast<float>(default_bodytype_feature_names().size());
    const float distance_score = 1.f / (1.f + std::max(0.f, best.distance));
    const float scale_penalty = std::abs(std::log(std::max(best.scale, 1e-6f)));
    const float scale_conf = std::clamp(1.f - scale_penalty / std::log(20.f), 0.20f, 1.f);
    const float base_confidence = std::clamp(
        0.35f * valid_ratio + 0.40f * margin + 0.25f * distance_score, 0.f, 1.f);

    result.distance = best.distance;
    result.margin = margin;
    result.confidence = std::clamp(base_confidence * scale_conf, 0.f, 1.f);
    const float shape_max_distance = std::min(model.max_distance, 3.0f);
    const float shape_min_margin = std::max(0.02f, model.unknown_margin * 0.25f);
    if (best.idx >= 0 && best.idx < static_cast<int>(model.labels.size()) &&
        best.distance <= shape_max_distance &&
        margin >= shape_min_margin) {
        result.label = model.labels[best.idx];
    }
    return result;
}

bool better_result(const BodyTypeResult& lhs, const BodyTypeResult& rhs) {
    const bool lhs_known = lhs.label != "unknown";
    const bool rhs_known = rhs.label != "unknown";
    if (lhs_known != rhs_known) return lhs_known;
    if (lhs.valid_features != rhs.valid_features) return lhs.valid_features > rhs.valid_features;
    if (std::abs(lhs.confidence - rhs.confidence) > 1e-6f) return lhs.confidence > rhs.confidence;
    if (lhs.distance < 0.f) return false;
    if (rhs.distance < 0.f) return true;
    return lhs.distance < rhs.distance;
}

bool is_known_bodytype_label(const std::string& label) {
    return label == "P5" || label == "P50" || label == "P95";
}

std::string smoothed_source(const std::string& source, int window_size) {
    std::string out = source.empty() ? "smooth" : source;
    const std::string suffix = "_smooth" + std::to_string(std::max(1, window_size));
    if (out.size() >= suffix.size() &&
        out.compare(out.size() - suffix.size(), suffix.size(), suffix) == 0) {
        return out;
    }
    return out + suffix;
}

std::string append_source_marker(const std::string& source, const std::string& marker) {
    if (source.empty() || source == "none") {
        return marker;
    }
    if (source.find(marker) != std::string::npos) {
        return source;
    }
    return source + "_" + marker;
}

BodyTypeResult apply_partial_p50_prior(const BodyTypeResult& raw,
                                       const BodyTypeFeatureVector& features,
                                       const BodyTypeModel& model) {
    if (raw.label != "unknown") return raw;
    if (!model_shape_ok(model)) return raw;
    if (features.valid_count < model.min_valid_features || features.valid_count > 3) return raw;
    if (label_index(model, "P50") < 0) return raw;

    BodyTypeResult out = raw;
    out.label = "P50";
    out.source = append_source_marker(out.source, "p50_prior");
    out.valid_features = features.valid_count;
    const float feature_bonus = 0.04f * static_cast<float>(
        std::max(0, features.valid_count - model.min_valid_features));
    out.confidence = std::clamp(std::max(out.confidence, 0.46f + feature_bonus), 0.35f, 0.58f);
    return out;
}

}  // namespace

BodyTypeTemporalSmoother::BodyTypeTemporalSmoother(BodyTypeTemporalConfig config)
    : config_(config) {
    config_.window_size = std::max(1, config_.window_size);
}

void BodyTypeTemporalSmoother::reset() {
    history_.clear();
}

BodyTypeResult BodyTypeTemporalSmoother::update(const BodyTypeResult& raw) {
    history_.push_back(raw);
    while (static_cast<int>(history_.size()) > config_.window_size) {
        history_.pop_front();
    }

    struct Vote {
        float weight{0.f};
        int count{0};
        int latest_index{-1};
        BodyTypeResult latest_result;
    };

    std::map<std::string, Vote> votes;
    for (size_t i = 0; i < history_.size(); ++i) {
        const BodyTypeResult& sample = history_[i];
        if (!is_known_bodytype_label(sample.label)) {
            continue;
        }
        const float weight = std::max(0.01f, std::clamp(sample.confidence, 0.f, 1.f));
        Vote& vote = votes[sample.label];
        vote.weight += weight;
        ++vote.count;
        vote.latest_index = static_cast<int>(i);
        vote.latest_result = sample;
    }

    if (votes.empty()) {
        BodyTypeResult out = raw;
        if (out.label.empty()) out.label = "unknown";
        return out;
    }

    std::string best_label;
    Vote best_vote;
    for (const auto& kv : votes) {
        const std::string& label = kv.first;
        const Vote& vote = kv.second;
        const bool better =
            best_label.empty() ||
            vote.weight > best_vote.weight + 1e-6f ||
            (std::abs(vote.weight - best_vote.weight) <= 1e-6f &&
             vote.latest_index > best_vote.latest_index);
        if (better) {
            best_label = label;
            best_vote = vote;
        }
    }

    float total_known_weight = 0.f;
    for (const auto& kv : votes) {
        total_known_weight += kv.second.weight;
    }

    BodyTypeResult out = best_vote.latest_result;
    out.label = best_label;
    out.confidence = best_vote.count > 0
        ? std::clamp(best_vote.weight / static_cast<float>(best_vote.count), 0.f, 1.f)
        : 0.f;
    if (total_known_weight > 1e-6f) {
        float second_weight = 0.f;
        for (const auto& kv : votes) {
            if (kv.first == best_label) continue;
            second_weight = std::max(second_weight, kv.second.weight);
        }
        out.margin = std::clamp((best_vote.weight - second_weight) / total_known_weight, 0.f, 1.f);
    }
    out.source = smoothed_source(out.source, config_.window_size);
    return out;
}

const std::vector<std::string>& default_bodytype_feature_names() {
    static const std::vector<std::string> kFeatures = {
        "shoulder_width_mm",
        "hip_width_mm",
        "upper_arm_mm",
        "torso_mm",
        "shoulder_to_arm",
        "torso_to_arm",
    };
    return kFeatures;
}

BodyTypeModel load_bodytype_model(const std::string& path) {
    BodyTypeModel model;
    if (path.empty()) return model;

    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) return model;

    model.model_type = static_cast<std::string>(fs["model_type"]);
    model.feature_names = read_string_sequence(fs["feature_names"]);
    model.labels = read_string_sequence(fs["prototype_labels"]);
    cv::Mat prototype_values;
    cv::Mat feature_scales;
    cv::Mat feature_value_scales;
    fs["prototype_values"] >> prototype_values;
    fs["feature_scales"] >> feature_scales;
    fs["feature_value_scales"] >> feature_value_scales;
    model.prototypes = mat_to_rows(prototype_values);
    model.feature_scales = mat_to_vector(feature_scales);
    model.feature_value_scales = mat_to_vector(feature_value_scales);
    if (!fs["min_valid_features"].empty()) {
        model.min_valid_features = std::max(1, static_cast<int>(fs["min_valid_features"]));
    }
    if (!fs["unknown_margin"].empty()) {
        model.unknown_margin = std::clamp(static_cast<float>(fs["unknown_margin"]), 0.f, 1.f);
    }
    if (!fs["max_distance"].empty()) {
        model.max_distance = std::max(0.1f, static_cast<float>(fs["max_distance"]));
    }

    if (model.feature_names.empty()) {
        model.feature_names = default_bodytype_feature_names();
    }
    if (model.feature_value_scales.empty()) {
        model.feature_value_scales.assign(default_bodytype_feature_names().size(), 1.f);
    }
    model.loaded = true;
    if (!model_shape_ok(model)) {
        model.loaded = false;
    }
    return model;
}

bool save_bodytype_model(const std::string& path,
                         const BodyTypeModel& model,
                         std::string* error) {
    if (error) error->clear();
    if (path.empty()) {
        if (error) *error = "empty model path";
        return false;
    }
    if (!model_shape_ok(model)) {
        if (error) *error = "invalid bodytype model shape";
        return false;
    }

    std::filesystem::path out_path(path);
    std::error_code ec;
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path(), ec);
        if (ec) {
            if (error) *error = "failed to create directory: " + out_path.parent_path().string();
            return false;
        }
    }

    cv::FileStorage fs(path, cv::FileStorage::WRITE);
    if (!fs.isOpened()) {
        if (error) *error = "failed to open model for writing";
        return false;
    }
    fs << "model_type" << (model.model_type.empty() ? "bodytype_scene_adapter_v1" : model.model_type);
    fs << "feature_names" << "[";
    for (const auto& name : model.feature_names) fs << name;
    fs << "]";
    fs << "prototype_labels" << "[";
    for (const auto& label : model.labels) fs << label;
    fs << "]";
    fs << "prototype_values" << rows_to_mat(model.prototypes);
    fs << "feature_scales" << vector_to_mat(model.feature_scales);
    std::vector<float> input_scales = model.feature_value_scales;
    if (input_scales.empty()) {
        input_scales.assign(default_bodytype_feature_names().size(), 1.f);
    }
    fs << "feature_value_scales" << vector_to_mat(input_scales);
    fs << "min_valid_features" << model.min_valid_features;
    fs << "unknown_margin" << model.unknown_margin;
    fs << "max_distance" << model.max_distance;
    fs.release();
    return true;
}

BodyTypeFeatureVector extract_bodytype_features(const std::vector<JointDistance>& edges) {
    BodyTypeFeatureVector features;
    features.values.assign(default_bodytype_feature_names().size(), -1.f);
    features.valid.assign(default_bodytype_feature_names().size(), 0);

    float shoulder_width = -1.f;
    float hip_width = -1.f;
    float upper_arm_l = -1.f;
    float upper_arm_r = -1.f;
    float torso_l = -1.f;
    float torso_r = -1.f;
    const bool has_shoulder = find_edge(edges, 5, 6, shoulder_width);
    const bool has_hip = find_edge(edges, 11, 12, hip_width);
    const bool has_upper_l = find_edge(edges, 5, 7, upper_arm_l);
    const bool has_upper_r = find_edge(edges, 6, 8, upper_arm_r);
    const bool has_torso_l = find_edge(edges, 5, 11, torso_l);
    const bool has_torso_r = find_edge(edges, 6, 12, torso_r);

    float upper_arm = -1.f;
    float torso = -1.f;
    const bool has_upper = mean_valid(upper_arm_l, has_upper_l, upper_arm_r, has_upper_r, upper_arm);
    const bool has_torso = mean_valid(torso_l, has_torso_l, torso_r, has_torso_r, torso);

    if (has_shoulder) set_feature(features, 0, shoulder_width);
    if (has_hip) set_feature(features, 1, hip_width);
    if (has_upper) set_feature(features, 2, upper_arm);
    if (has_torso) set_feature(features, 3, torso);
    if (has_shoulder && has_upper && upper_arm > 1e-3f) {
        set_feature(features, 4, shoulder_width / upper_arm);
    }
    if (has_torso && has_upper && upper_arm > 1e-3f) {
        set_feature(features, 5, torso / upper_arm);
    }
    return features;
}

BodyTypeModel adapt_bodytype_model_to_anchor(const BodyTypeModel& base_model,
                                             const std::string& anchor_label,
                                             const BodyTypeFeatureVector& anchor_features) {
    BodyTypeModel adapted = base_model;
    adapted.loaded = false;
    if (!model_shape_ok(base_model) || anchor_features.valid_count < base_model.min_valid_features) {
        return adapted;
    }

    const int anchor_idx = label_index(base_model, anchor_label);
    if (anchor_idx < 0) {
        return adapted;
    }

    adapted.model_type = "bodytype_scene_anchor_v1";
    adapted.prototypes = base_model.prototypes;
    adapted.feature_scales = base_model.feature_scales;

    const std::vector<float>& base_anchor = base_model.prototypes[static_cast<size_t>(anchor_idx)];
    for (size_t j = 0; j < anchor_features.values.size(); ++j) {
        if (j >= base_anchor.size() || !anchor_features.valid[j]) continue;
        const float anchor_value = calibrated_feature_value(anchor_features, base_model, j);
        const float base_value = base_anchor[j];
        if (!std::isfinite(anchor_value) || anchor_value <= 0.f ||
            !std::isfinite(base_value) || base_value <= 1e-6f) {
            continue;
        }

        if (j < 4) {
            const float scale = std::clamp(anchor_value / base_value, 0.05f, 100.f);
            for (auto& row : adapted.prototypes) {
                row[j] = std::max(1e-3f, row[j] * scale);
            }
            adapted.feature_scales[j] = std::max(1e-3f, adapted.feature_scales[j] * scale);
        } else {
            const float offset = anchor_value - base_value;
            for (auto& row : adapted.prototypes) {
                row[j] = std::max(1e-3f, row[j] + offset);
            }
            adapted.feature_scales[j] = std::max(adapted.feature_scales[j], std::abs(offset) * 0.25f);
        }
    }

    adapted.unknown_margin = std::min(adapted.unknown_margin, 0.04f);
    adapted.max_distance = std::max(adapted.max_distance, 6.0f);
    adapted.loaded = true;
    adapted.loaded = model_shape_ok(adapted);
    return adapted;
}

BodyTypeModel adapt_bodytype_model_to_rgb_scene_anchor(const BodyTypeModel& base_model,
                                                       const std::string& anchor_label,
                                                       const BodyTypeFeatureVector& anchor_features) {
    BodyTypeModel adapted = adapt_bodytype_model_to_anchor(base_model, anchor_label, anchor_features);
    if (!adapted.loaded) {
        return adapted;
    }
    adapted.model_type = "bodytype_rgb_scene_anchor_v1";
    apply_feature_weights_as_scales(adapted, rgb_scene_feature_weights());
    adapted.unknown_margin = std::min(adapted.unknown_margin, 0.03f);
    adapted.max_distance = std::max(adapted.max_distance, 8.0f);
    adapted.loaded = model_shape_ok(adapted);
    return adapted;
}

BodyTypeModel calibrate_bodytype_model_input_to_anchor(const BodyTypeModel& base_model,
                                                       const std::string& anchor_label,
                                                       const BodyTypeFeatureVector& anchor_features) {
    BodyTypeModel calibrated = base_model;
    calibrated.loaded = false;
    if (!model_shape_ok(base_model) || anchor_features.valid_count < base_model.min_valid_features) {
        return calibrated;
    }

    const int anchor_idx = label_index(base_model, anchor_label);
    if (anchor_idx < 0) {
        return calibrated;
    }

    calibrated.model_type = "bodytype_input_coordinate_calib_v1";
    calibrated.prototypes = base_model.prototypes;
    calibrated.feature_scales = base_model.feature_scales;
    calibrated.feature_value_scales = base_model.feature_value_scales;
    if (calibrated.feature_value_scales.empty()) {
        calibrated.feature_value_scales.assign(default_bodytype_feature_names().size(), 1.f);
    }

    const std::vector<float>& target_anchor = base_model.prototypes[static_cast<size_t>(anchor_idx)];
    for (size_t j = 0; j < anchor_features.values.size(); ++j) {
        if (j >= target_anchor.size() || j >= calibrated.feature_value_scales.size() ||
            !anchor_features.valid[j]) {
            continue;
        }
        const float measured_value = anchor_features.values[j];
        const float target_value = target_anchor[j];
        if (!std::isfinite(measured_value) || measured_value <= 1e-6f ||
            !std::isfinite(target_value) || target_value <= 1e-6f) {
            continue;
        }
        calibrated.feature_value_scales[j] = std::clamp(target_value / measured_value, 0.01f, 100.f);
    }

    calibrated.loaded = true;
    calibrated.loaded = model_shape_ok(calibrated);
    return calibrated;
}

BodyTypeResult classify_bodytype_from_edges(const std::vector<JointDistance>& measured_edges,
                                            const std::vector<JointDistance>& estimated_edges,
                                            const BodyTypeModel& model) {
    const BodyTypeFeatureVector estimated_features = extract_bodytype_features(estimated_edges);
    const BodyTypeFeatureVector measured_features = extract_bodytype_features(measured_edges);
    BodyTypeResult estimated =
        classify_one_source(estimated_features, model, estimated_edges.empty() ? "none" : "est");
    BodyTypeResult measured =
        classify_one_source(measured_features, model, measured_edges.empty() ? "none" : "meas");
    if (estimated.label == "unknown" && estimated_features.valid_count >= model.min_valid_features) {
        const BodyTypeResult normalized =
            classify_scale_normalized_source(estimated_features, model, estimated_edges.empty() ? "none" : "est");
        if (better_result(normalized, estimated)) estimated = normalized;
    }
    if (measured.label == "unknown" && measured_features.valid_count >= model.min_valid_features) {
        const BodyTypeResult normalized =
            classify_scale_normalized_source(measured_features, model, measured_edges.empty() ? "none" : "meas");
        if (better_result(normalized, measured)) measured = normalized;
    }

    estimated = apply_partial_p50_prior(estimated, estimated_features, model);
    measured = apply_partial_p50_prior(measured, measured_features, model);

    if (better_result(estimated, measured)) return estimated;
    return measured;
}
