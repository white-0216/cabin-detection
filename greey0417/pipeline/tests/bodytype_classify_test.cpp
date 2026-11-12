#include "bodytype_classify.h"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

JointDistance edge(int a, int b, float mm) {
    JointDistance out;
    out.joint_a = a;
    out.joint_b = b;
    out.dist_mm = mm;
    out.valid = true;
    return out;
}

BodyTypeModel make_model() {
    BodyTypeModel model;
    model.loaded = true;
    model.feature_names = default_bodytype_feature_names();
    model.labels = {"P5", "P50", "P95"};
    model.min_valid_features = 3;
    model.unknown_margin = 0.08f;
    model.feature_scales = {45.f, 24.f, 22.f, 36.f, 0.08f, 0.08f};
    model.prototypes = {
        {277.164f, 157.501f, 164.035f, 272.362f, 1.6897f, 1.6604f},
        {332.272f, 186.152f, 193.070f, 322.198f, 1.7210f, 1.6688f},
        {367.627f, 206.991f, 207.599f, 327.967f, 1.7708f, 1.5798f},
    };
    return model;
}

int fail(const std::string& message) {
    std::cerr << message << std::endl;
    return 1;
}

BodyTypeResult bodytype_result(const std::string& label, float confidence) {
    BodyTypeResult result;
    result.label = label;
    result.confidence = confidence;
    result.source = "est";
    result.valid_features = 6;
    return result;
}

}  // namespace

int main() {
    const BodyTypeModel model = make_model();

    const std::vector<JointDistance> p50_edges = {
        edge(5, 7, 193.070f),
        edge(6, 8, 193.070f),
        edge(5, 11, 322.198f),
        edge(6, 12, 322.198f),
        edge(5, 6, 332.272f),
        edge(11, 12, 186.152f),
    };
    const BodyTypeResult p50 = classify_bodytype_from_edges({}, p50_edges, model);
    if (p50.label != "P50") return fail("expected calibrated P50 edges to classify as P50");
    if (p50.source != "est") return fail("expected estimated edges to be preferred");
    if (p50.valid_features != 6) return fail("expected six valid bodytype features");
    if (!(p50.confidence > 0.6f && p50.confidence <= 1.0f)) {
        return fail("expected useful confidence for exact P50 prototype");
    }

    const std::vector<JointDistance> sparse_edges = {
        edge(5, 6, 332.272f),
        edge(11, 12, 186.152f),
    };
    const BodyTypeResult sparse = classify_bodytype_from_edges({}, sparse_edges, model);
    if (sparse.label != "unknown") return fail("expected sparse edges to classify as unknown");
    if (sparse.valid_features >= model.min_valid_features) {
        return fail("expected sparse edges to stay below min_valid_features");
    }

    const std::vector<JointDistance> weak_three_feature_person_edges = {
        edge(5, 7, 980.0f),
        edge(6, 8, 980.0f),
        edge(5, 6, 4480.0f),
    };
    const BodyTypeResult weak_three_feature_person =
        classify_bodytype_from_edges({}, weak_three_feature_person_edges, model);
    if (weak_three_feature_person.label != "P50") {
        return fail("expected weak three-feature person sample to fall back to P50");
    }
    if (!(weak_three_feature_person.confidence >= 0.35f &&
          weak_three_feature_person.confidence <= 0.65f)) {
        return fail("expected P50 fallback confidence to be moderate");
    }

    const std::vector<JointDistance> scaled_p50_edges = {
        edge(5, 7, 1930.70f),
        edge(6, 8, 1930.70f),
        edge(5, 11, 3221.98f),
        edge(6, 12, 3221.98f),
        edge(5, 6, 3322.72f),
        edge(11, 12, 1861.52f),
    };
    const BodyTypeResult scaled = classify_bodytype_from_edges({}, scaled_p50_edges, model);
    if (scaled.label != "P50") return fail("expected scale-normalized P50 edges to classify as P50");
    if (!(scaled.confidence > 0.2f && scaled.confidence < p50.confidence)) {
        return fail("expected scale-normalized classification to have reduced confidence");
    }

    BodyTypeModel input_calibrated_model = model;
    input_calibrated_model.feature_value_scales = {10.f, 10.f, 10.f, 10.f, 1.f, 1.f};
    const std::vector<JointDistance> small_p50_edges = {
        edge(5, 7, 19.307f),
        edge(6, 8, 19.307f),
        edge(5, 11, 32.2198f),
        edge(6, 12, 32.2198f),
        edge(5, 6, 33.2272f),
        edge(11, 12, 18.6152f),
    };
    const BodyTypeResult input_calibrated =
        classify_bodytype_from_edges({}, small_p50_edges, input_calibrated_model);
    if (input_calibrated.label != "P50") {
        return fail("expected feature_value_scales to calibrate input features without moving prototypes");
    }

    BodyTypeFeatureVector small_p50_anchor = extract_bodytype_features(small_p50_edges);
    BodyTypeModel startup_coord_model =
        calibrate_bodytype_model_input_to_anchor(model, "P50", small_p50_anchor);
    if (!startup_coord_model.loaded) {
        return fail("expected startup coordinate calibration model to load");
    }
    if (std::abs(startup_coord_model.prototypes[1][0] - model.prototypes[1][0]) > 1e-4f) {
        return fail("expected startup coordinate calibration to keep P50 prototype unchanged");
    }
    if (std::abs(startup_coord_model.prototypes[0][0] - model.prototypes[0][0]) > 1e-4f ||
        std::abs(startup_coord_model.prototypes[2][0] - model.prototypes[2][0]) > 1e-4f) {
        return fail("expected startup coordinate calibration to keep P5/P95 prototypes unchanged");
    }
    if (std::abs(startup_coord_model.feature_value_scales[0] - 10.0f) > 1e-3f ||
        std::abs(startup_coord_model.feature_value_scales[1] - 10.0f) > 1e-3f) {
        return fail("expected startup coordinate calibration to update input coordinate scales");
    }
    const BodyTypeResult startup_coord_result =
        classify_bodytype_from_edges({}, small_p50_edges, startup_coord_model);
    if (startup_coord_result.label != "P50") {
        return fail("expected startup coordinate calibration to classify anchor as its true percentile");
    }

    const std::vector<JointDistance> inconsistent_edges = {
        edge(5, 7, 50.0f),
        edge(6, 8, 60.0f),
        edge(5, 11, 3000.0f),
        edge(6, 12, 3100.0f),
        edge(5, 6, 120.0f),
        edge(11, 12, 2200.0f),
    };
    const BodyTypeResult inconsistent = classify_bodytype_from_edges({}, inconsistent_edges, model);
    if (inconsistent.label != "unknown") return fail("expected inconsistent outlier to classify as unknown");

    BodyTypeFeatureVector scaled_anchor = extract_bodytype_features(scaled_p50_edges);
    BodyTypeModel adapted_p50 = adapt_bodytype_model_to_anchor(model, "P50", scaled_anchor);
    const BodyTypeResult adapted_scaled = classify_bodytype_from_edges({}, scaled_p50_edges, adapted_p50);
    if (adapted_scaled.label != "P50") {
        return fail("expected P50 scene anchor to adapt scaled features into P50, got " +
                    adapted_scaled.label + " src=" + adapted_scaled.source);
    }
    if (adapted_scaled.source != "est") {
        return fail("expected adapted P50 classification to use estimated source");
    }

    const std::vector<JointDistance> three_feature_scene_p50_edges = {
        edge(5, 7, 980.0f),
        edge(6, 8, 980.0f),
        edge(5, 6, 4480.0f),
    };
    BodyTypeFeatureVector three_feature_anchor =
        extract_bodytype_features(three_feature_scene_p50_edges);
    if (three_feature_anchor.valid_count != 3) {
        return fail("expected three-feature anchor sample");
    }
    BodyTypeModel three_feature_scene_model =
        adapt_bodytype_model_to_anchor(model, "P50", three_feature_anchor);
    const BodyTypeResult three_feature_result =
        classify_bodytype_from_edges({}, three_feature_scene_p50_edges, three_feature_scene_model);
    if (three_feature_result.label != "P50") {
        return fail("expected three-feature scene anchor to classify as P50");
    }

    const std::vector<JointDistance> current_scene_p95_edges = {
        edge(5, 7, 1200.0f),
        edge(6, 8, 1190.0f),
        edge(5, 11, 2400.0f),
        edge(6, 12, 2420.0f),
        edge(5, 6, 4850.0f),
        edge(11, 12, 2030.0f),
    };
    BodyTypeFeatureVector p95_anchor = extract_bodytype_features(current_scene_p95_edges);
    BodyTypeModel adapted_p95 = adapt_bodytype_model_to_anchor(model, "P95", p95_anchor);
    const BodyTypeResult adapted_p95_result =
        classify_bodytype_from_edges({}, current_scene_p95_edges, adapted_p95);
    if (adapted_p95_result.label != "P95") {
        return fail("expected P95 anchor to remain P95, not be forced to P50");
    }

    const std::vector<JointDistance> rgb_scene_p50_edges = {
        edge(5, 7, 934.7f),
        edge(6, 8, 934.7f),
        edge(5, 11, 2114.95f),
        edge(6, 12, 2114.95f),
        edge(5, 6, 4486.4f),
        edge(11, 12, 1672.05f),
    };
    BodyTypeFeatureVector rgb_scene_anchor = extract_bodytype_features(rgb_scene_p50_edges);
    BodyTypeModel rgb_scene_model =
        adapt_bodytype_model_to_rgb_scene_anchor(model, "P50", rgb_scene_anchor);
    if (!rgb_scene_model.loaded || rgb_scene_model.model_type != "bodytype_rgb_scene_anchor_v1") {
        return fail("expected RGB scene anchor model to load");
    }
    if (!(rgb_scene_model.feature_scales[4] > adapted_p50.feature_scales[4] &&
          rgb_scene_model.feature_scales[5] > adapted_p50.feature_scales[5])) {
        return fail("expected RGB scene model to downweight unstable ratio features");
    }
    const BodyTypeResult rgb_anchor_result =
        classify_bodytype_from_edges({}, rgb_scene_p50_edges, rgb_scene_model);
    if (rgb_anchor_result.label != "P50") {
        return fail("expected RGB P50 anchor to classify as P50");
    }
    const std::vector<JointDistance> rgb_scene_p95_edges = {
        edge(5, 7, 1005.0f),
        edge(6, 8, 1005.0f),
        edge(5, 11, 2152.8f),
        edge(6, 12, 2152.8f),
        edge(5, 6, 4963.8f),
        edge(11, 12, 1859.2f),
    };
    const BodyTypeResult rgb_p95_result =
        classify_bodytype_from_edges({}, rgb_scene_p95_edges, rgb_scene_model);
    if (rgb_p95_result.label != "P95") {
        return fail("expected RGB scene-relative P95 sample to classify as P95");
    }

    const std::string tmp_model_path = "/tmp/bodytype_scene_adapter_test.yml";
    std::string save_error;
    if (!save_bodytype_model(tmp_model_path, adapted_p95, &save_error)) {
        return fail("expected adapted model to save: " + save_error);
    }
    BodyTypeModel reloaded_p95 = load_bodytype_model(tmp_model_path);
    const BodyTypeResult reloaded_p95_result =
        classify_bodytype_from_edges({}, current_scene_p95_edges, reloaded_p95);
    if (reloaded_p95_result.label != "P95") {
        return fail("expected saved scene adapter model to reload and classify P95");
    }

    const std::string tmp_rgb_scene_model_path = "/tmp/bodytype_rgb_scene_adapter_test.yml";
    if (!save_bodytype_model(tmp_rgb_scene_model_path, rgb_scene_model, &save_error)) {
        return fail("expected RGB scene model to save: " + save_error);
    }
    BodyTypeModel reloaded_rgb_scene = load_bodytype_model(tmp_rgb_scene_model_path);
    const BodyTypeResult reloaded_rgb_result =
        classify_bodytype_from_edges({}, rgb_scene_p95_edges, reloaded_rgb_scene);
    if (reloaded_rgb_result.label != "P95") {
        return fail("expected saved RGB scene model to reload and classify P95");
    }

    const std::string tmp_input_scaled_model_path = "/tmp/bodytype_input_scaled_test.yml";
    if (!save_bodytype_model(tmp_input_scaled_model_path, input_calibrated_model, &save_error)) {
        return fail("expected input calibrated model to save: " + save_error);
    }
    BodyTypeModel reloaded_input_scaled = load_bodytype_model(tmp_input_scaled_model_path);
    const BodyTypeResult reloaded_input_scaled_result =
        classify_bodytype_from_edges({}, small_p50_edges, reloaded_input_scaled);
    if (reloaded_input_scaled_result.label != "P50") {
        return fail("expected saved input calibrated model to reload feature_value_scales");
    }

    BodyTypeTemporalSmoother smoother({5});
    for (int i = 0; i < 4; ++i) {
        BodyTypeResult smoothed = smoother.update(bodytype_result("P50", 0.78f));
        if (smoothed.label != "P50") {
            return fail("expected stable P50 history to stay P50");
        }
    }
    BodyTypeResult one_frame_p95 = smoother.update(bodytype_result("P95", 0.52f));
    if (one_frame_p95.label != "P50") {
        return fail("expected one low-confidence P95 frame to be suppressed by 5-frame weighted vote");
    }
    if (one_frame_p95.source.find("smooth5") == std::string::npos) {
        return fail("expected smoothed bodytype source marker");
    }

    smoother.update(bodytype_result("P95", 0.92f));
    smoother.update(bodytype_result("P95", 0.92f));
    BodyTypeResult weighted_p95 = smoother.update(bodytype_result("P95", 0.92f));
    if (weighted_p95.label != "P95") {
        return fail("expected sustained high-confidence P95 frames to win weighted vote");
    }

    BodyTypeResult with_unknown = smoother.update(bodytype_result("unknown", 0.99f));
    if (with_unknown.label != "P95") {
        return fail("expected unknown frame not to overwrite known weighted vote");
    }

    smoother.reset();
    BodyTypeResult after_reset = smoother.update(bodytype_result("unknown", 0.0f));
    if (after_reset.label != "unknown") {
        return fail("expected reset smoother with unknown input to return unknown");
    }

    return 0;
}
