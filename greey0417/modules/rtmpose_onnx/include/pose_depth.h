#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

// Camera intrinsics/distortion used for depth back-projection.
struct CameraParam {
    double fx{505.163}, fy{505.077}, cx{520.519}, cy{521.047};
    double skew{0.0};
    double k1{19.5157}, k2{12.6314}, k3{0.619415}, k4{19.7907}, k5{19.2669}, k6{3.34924};
    double p1{7.62024e-05}, p2{7.50787e-06};
    bool fisheye{false}; // true: OpenCV fisheye model with k1..k4, false: Brown-Conrady with k1..k6/p1/p2
    double depth_scale{1.0}; // raw depth * depth_scale => z (mm)
    cv::Size alignedSize{1024, 1024}; // target size after align (color=depth)
};

cv::Mat cameraMatrix(const CameraParam& cam);
cv::Mat distortionCoeffs(const CameraParam& cam);
std::vector<cv::Point2f> undistortPixelsToNormalized(const std::vector<cv::Point2f>& pts,
                                                     const CameraParam& cam);
cv::Point2f undistortPixelToNormalized(const cv::Point2f& pt, const CameraParam& cam);

// Back-project 2D keypoints (pixel coords in aligned color/depth space) to 3D millimeters.
// Missing depth or unusable rays (for example fisheye edge rays that diverge during
// undistortion) return NaN for that joint.
std::vector<cv::Point3f> keypointsTo3D(const std::vector<cv::Point2f>& kps,
                                       const cv::Mat& depth,
                                       const CameraParam& cam);

// Euclidean distance in mm; returns -1 if either point is invalid or the distance
// is clearly outside any reasonable scene scale.
float distanceMm(const cv::Point3f& a, const cv::Point3f& b);

// Scale intrinsics when the working image size differs from cam.alignedSize.
// Scales fx, fy, cx, cy, skew by image resize ratio and updates alignedSize.
CameraParam scaleCameraForSize(const CameraParam& cam, const cv::Size& new_size);
