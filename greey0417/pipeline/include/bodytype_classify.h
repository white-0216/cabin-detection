#pragma once

#include <deque>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "detection.h"

struct BodyTypeFeatureVector {
    std::vector<float> values;
    std::vector<unsigned char> valid;
    int valid_count{0};
};

struct BodyTypeModel {
    bool loaded{false};
    std::string model_type;
    std::vector<std::string> feature_names;
    std::vector<std::string> labels;
    std::vector<std::vector<float>> prototypes;
    std::vector<float> feature_scales;
    std::vector<float> feature_value_scales;
    int min_valid_features{4};
    float unknown_margin{0.08f};
    float max_distance{6.0f};
};

struct BodyTypeResult {
    std::string label{"unknown"};
    float confidence{0.f};
    std::string source{"none"};
    float distance{-1.f};
    float margin{0.f};
    int valid_features{0};
};

struct BodyTypeTemporalConfig {
    int window_size{5};
};

class BodyTypeTemporalSmoother {
public:
    explicit BodyTypeTemporalSmoother(BodyTypeTemporalConfig config = {});

    BodyTypeResult update(const BodyTypeResult& raw);
    void reset();

private:
    BodyTypeTemporalConfig config_;
    std::deque<BodyTypeResult> history_;
};

const std::vector<std::string>& default_bodytype_feature_names();

BodyTypeModel load_bodytype_model(const std::string& path);

bool save_bodytype_model(const std::string& path,
                         const BodyTypeModel& model,
                         std::string* error = nullptr);

BodyTypeFeatureVector extract_bodytype_features(const std::vector<JointDistance>& edges);

BodyTypeModel adapt_bodytype_model_to_anchor(const BodyTypeModel& base_model,
                                             const std::string& anchor_label,
                                             const BodyTypeFeatureVector& anchor_features);

BodyTypeModel adapt_bodytype_model_to_rgb_scene_anchor(const BodyTypeModel& base_model,
                                                       const std::string& anchor_label,
                                                       const BodyTypeFeatureVector& anchor_features);

BodyTypeModel calibrate_bodytype_model_input_to_anchor(const BodyTypeModel& base_model,
                                                       const std::string& anchor_label,
                                                       const BodyTypeFeatureVector& anchor_features);

BodyTypeResult classify_bodytype_from_edges(const std::vector<JointDistance>& measured_edges,
                                            const std::vector<JointDistance>& estimated_edges,
                                            const BodyTypeModel& model);
