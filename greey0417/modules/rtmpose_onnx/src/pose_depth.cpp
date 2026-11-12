#include "pose_depth.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {
cv::Point2f invalidNormalizedPoint() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    return {nan, nan};
}

uint16_t sampleDepthRobust(const cv::Mat& depth, int x, int y) {
    if (x < 0 || y < 0 || x >= depth.cols || y >= depth.rows) return 0;

    // Collect non-zero values in a small neighborhood.
    const int r = 2;
    std::vector<uint16_t> samples;
    samples.reserve((2 * r + 1) * (2 * r + 1));
    for (int dy = -r; dy <= r; ++dy) {
        int yy = y + dy;
        if (yy < 0 || yy >= depth.rows) continue;
        const uint16_t* row = depth.ptr<uint16_t>(yy);
        for (int dx = -r; dx <= r; ++dx) {
            int xx = x + dx;
            if (xx < 0 || xx >= depth.cols) continue;
            if (row[xx] != 0) {
                samples.push_back(row[xx]);
            }
        }
    }
    if (samples.empty()) return 0;

    auto median_u16 = [](std::vector<uint16_t>& v) -> uint16_t {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    uint16_t median = median_u16(samples);
    if (samples.size() < 3) {
        return median;
    }

    // Reject outliers around the neighborhood median, then take median again.
    const int center = static_cast<int>(median);
    const int thr = std::max(30, static_cast<int>(std::round(center * 0.08)));
    std::vector<uint16_t> inliers;
    inliers.reserve(samples.size());
    for (uint16_t d : samples) {
        if (std::abs(static_cast<int>(d) - center) <= thr) {
            inliers.push_back(d);
        }
    }
    if (inliers.size() < 3) {
        return median;
    }
    return median_u16(inliers);
}

bool isReasonableNormalizedRay(const cv::Point2f& pn, bool fisheye) {
    if (!std::isfinite(pn.x) || !std::isfinite(pn.y)) return false;
    if (!fisheye) return true;

    // OpenCV fisheye::undistortPoints returns perspective normalized coordinates.
    // For ultra-wide (>180 deg) lenses, edge pixels can map to huge values or
    // hit the OpenCV failure sentinel (-1e6). Both cases are outside the usable
    // front-facing back-projection cone for x=pn.x*z / y=pn.y*z.
    static constexpr float kMaxAbsNorm = 5.0f;
    return std::abs(pn.x) <= kMaxAbsNorm && std::abs(pn.y) <= kMaxAbsNorm;
}

void sanitizeNormalizedRays(std::vector<cv::Point2f>& pts, bool fisheye) {
    for (auto& p : pts) {
        if (!isReasonableNormalizedRay(p, fisheye)) {
            p = invalidNormalizedPoint();
        }
    }
}
} // namespace

cv::Mat cameraMatrix(const CameraParam& cam) {
    return (cv::Mat_<double>(3, 3) << cam.fx, cam.skew, cam.cx,
                                         0.0, cam.fy, cam.cy,
                                         0.0, 0.0, 1.0);
}

cv::Mat distortionCoeffs(const CameraParam& cam) {
    if (cam.fisheye) {
        return (cv::Mat_<double>(4, 1) << cam.k1, cam.k2, cam.k3, cam.k4);
    }
    return (cv::Mat_<double>(1, 8) << cam.k1, cam.k2, cam.p1, cam.p2,
                                      cam.k3, cam.k4, cam.k5, cam.k6);
}

std::vector<cv::Point2f> undistortPixelsToNormalized(const std::vector<cv::Point2f>& pts,
                                                     const CameraParam& cam) {
    std::vector<cv::Point2f> out;
    if (pts.empty()) return out;
    const cv::Mat K = cameraMatrix(cam);
    const cv::Mat dist = distortionCoeffs(cam);
    if (cam.fisheye) {
        cv::fisheye::undistortPoints(pts, out, K, dist);
    } else {
        cv::undistortPoints(pts, out, K, dist);
    }
    sanitizeNormalizedRays(out, cam.fisheye);
    return out;
}

cv::Point2f undistortPixelToNormalized(const cv::Point2f& pt, const CameraParam& cam) {
    const std::vector<cv::Point2f> out = undistortPixelsToNormalized(std::vector<cv::Point2f>{pt}, cam);
    if (out.empty()) {
        return {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
    }
    return out.front();
}

std::vector<cv::Point3f> keypointsTo3D(const std::vector<cv::Point2f>& kps,
                                       const cv::Mat& depth,
                                       const CameraParam& cam) {
    std::vector<cv::Point3f> out(kps.size(),
        {std::numeric_limits<float>::quiet_NaN(),
         std::numeric_limits<float>::quiet_NaN(),
         std::numeric_limits<float>::quiet_NaN()});

    if (depth.empty() || depth.type() != CV_16UC1) return out;

    for (size_t i = 0; i < kps.size(); ++i) {
        const auto& p = kps[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) continue;

        const int x = static_cast<int>(std::round(p.x));
        const int y = static_cast<int>(std::round(p.y));
        uint16_t d = sampleDepthRobust(depth, x, y);
        if (d == 0) continue;

        const cv::Point2f pn = undistortPixelToNormalized(p, cam);
        if (!isReasonableNormalizedRay(pn, cam.fisheye)) continue;

        double z = static_cast<double>(d) * cam.depth_scale; // mm
        out[i] = cv::Point3f(static_cast<float>(pn.x * z),
                             static_cast<float>(pn.y * z),
                             static_cast<float>(z));
    }
    return out;
}

float distanceMm(const cv::Point3f& a, const cv::Point3f& b) {
    if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) ||
        !std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.z)) {
        return -1.f;
    }
    const float dist = cv::norm(a - b);
    static constexpr float kMaxReasonableDistanceMm = 100000.0f;
    if (!std::isfinite(dist) || dist > kMaxReasonableDistanceMm) {
        return -1.f;
    }
    return dist;
}

CameraParam scaleCameraForSize(const CameraParam& cam, const cv::Size& new_size) {
    if (cam.alignedSize.width <= 0 || cam.alignedSize.height <= 0 ||
        new_size.width <= 0 || new_size.height <= 0) {
        return cam;
    }
    double sx = static_cast<double>(new_size.width) / static_cast<double>(cam.alignedSize.width);
    double sy = static_cast<double>(new_size.height) / static_cast<double>(cam.alignedSize.height);
    CameraParam out = cam;
    out.fx *= sx;
    out.fy *= sy;
    out.skew *= sx;
    out.cx *= sx;
    out.cy *= sy;
    out.alignedSize = new_size;
    return out;
}
