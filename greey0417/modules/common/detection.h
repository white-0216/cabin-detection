#pragma once

#include <opencv2/opencv.hpp>
#include <limits>
#include <string>
#include <vector>

struct Detection {
    cv::Rect bbox;   // x, y, w, h in original image coords
    float score{0.f};
    int cls{0};
};

struct JointAngle {
    int joint_a{-1};
    int joint_b{-1};
    int joint_c{-1};
    float angle_deg{std::numeric_limits<float>::quiet_NaN()};
    bool valid{false};
};

struct JointDistance {
    int joint_a{-1};
    int joint_b{-1};
    float dist_mm{-1.f};
    bool valid{false};
};

struct PersonResult {
    Detection det;
    std::string det_label;
    std::string seat_region;
    cv::Rect face_bbox;
    std::vector<cv::Point2f> kps2d;
    std::vector<cv::Point3f> kps3d;        // 3D from measured depth (if available)
    std::vector<cv::Point3f> kps3d_est;    // 3D from estimated depth (lite-mono)
    std::vector<JointAngle> pose_angles;   // all angles built by adjacent triplets
    std::vector<JointDistance> upper_body_adj_dist_mm;      // measured depth
    std::vector<JointDistance> upper_body_adj_dist_mm_est;  // estimated depth
    bool bbox_only{false};                 // true for rear passenger bbox-only mode
    bool has_face{false};
    bool foot_on_dashboard{false};         // smoothed state
    bool head_near_dashboard{false};       // smoothed state
    bool foot_on_dashboard_raw{false};     // raw frame-level trigger
    bool head_near_dashboard_raw{false};   // raw frame-level trigger
    float face_score{0.f};
    float foot_on_dashboard_score{0.f};    // 0~1 rule score
    float head_near_dashboard_score{0.f};  // 0~1 rule score
    int behavior_track_id{-1};             // lightweight IoU track id (onnx path)
    std::string belt_label;
    float belt_prob{0.f};
    std::string age_label;
    float age_prob{0.f};
    std::string gender_label;
    float gender_prob{0.f};
    std::string babyseat_dir_label;
    float babyseat_dir_prob{0.f};
    float shoulder_dist_mm{-1.f};        // from measured depth
    float shoulder_dist_mm_est{-1.f};    // from estimated depth
    float upper_body_length_mm{-1.f};      // sum of valid upper-body adjacent links (measured depth)
    float upper_body_length_mm_est{-1.f};  // sum of valid upper-body adjacent links (estimated depth)
    float height_mm{-1.f};                 // inferred from upper-body 3D distances (measured depth)
    float height_mm_unclamped{-1.f};       // unclamped raw regression output (measured depth)
    float height_mm_est{-1.f};             // inferred from upper-body 3D distances (estimated depth)
    float height_mm_est_unclamped{-1.f};   // unclamped raw regression output (estimated depth)
    float height_conf{0.f};                // [0,1], measured depth confidence
    float height_conf_est{0.f};            // [0,1], estimated depth confidence
    std::string bodytype_label;            // P5/P50/P95/unknown from upper-body joint distances
    float bodytype_conf{0.f};              // [0,1], prototype classifier confidence
    std::string bodytype_src;              // est/meas/none
    float bodytype_distance{-1.f};         // normalized distance to nearest prototype
    float bodytype_margin{0.f};            // normalized gap to second nearest prototype
    int bodytype_valid_features{0};        // valid features used by classifier
    std::string bodytype_raw_label;        // pre-temporal-smoothing bodytype label
    float bodytype_raw_conf{0.f};          // pre-temporal-smoothing confidence
    std::string bodytype_raw_src;          // pre-temporal-smoothing source
    float bodytype_raw_distance{-1.f};     // pre-temporal-smoothing distance
    float bodytype_raw_margin{0.f};        // pre-temporal-smoothing margin
    int bodytype_raw_valid_features{0};    // pre-temporal-smoothing valid features
};

inline cv::Rect clampRect(const cv::Rect& r, const cv::Size& size) {
    int x = std::max(0, r.x);
    int y = std::max(0, r.y);
    int w = std::max(0, std::min(r.x + r.width, size.width) - x);
    int h = std::max(0, std::min(r.y + r.height, size.height) - y);
    return {x, y, w, h};
}
