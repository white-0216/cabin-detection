#include "pose_angle.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kEps = 1e-4f;
constexpr std::array<std::array<int, 2>, 19> kSkeletonLinks = {{
    {15, 13}, {13, 11}, {16, 14}, {14, 12}, {11, 12},
    {5, 11},  {6, 12},  {5, 6},   {5, 7},   {6, 8},
    {7, 9},   {8, 10},  {1, 2},   {0, 1},   {0, 2},
    {1, 3},   {2, 4},   {3, 5},   {4, 6}
}};

bool isFinitePoint(const cv::Point2f& p)
{
    return std::isfinite(p.x) && std::isfinite(p.y);
}

bool computeTripletAngle(const cv::Point2f& a,
                         const cv::Point2f& b,
                         const cv::Point2f& c,
                         float& out_angle_deg)
{
    if (!isFinitePoint(a) || !isFinitePoint(b) || !isFinitePoint(c)) {
        return false;
    }

    const cv::Point2f ba = a - b;
    const cv::Point2f bc = c - b;
    const float norm_ba = std::hypot(ba.x, ba.y);
    const float norm_bc = std::hypot(bc.x, bc.y);
    if (norm_ba <= kEps || norm_bc <= kEps) {
        return false;
    }

    float cos_theta = (ba.x * bc.x + ba.y * bc.y) / (norm_ba * norm_bc);
    cos_theta = std::max(-1.0f, std::min(1.0f, cos_theta));
    const float angle = std::acos(cos_theta) * 180.0f / kPi;
    if (!std::isfinite(angle)) {
        return false;
    }

    out_angle_deg = angle;
    return true;
}

} // namespace

std::vector<JointAngle> computeAdjacentJointAngles(const std::vector<cv::Point2f>& kps2d)
{
    std::vector<JointAngle> result;
    const int joint_count = static_cast<int>(kps2d.size());
    if (joint_count <= 0) {
        return result;
    }

    std::vector<std::vector<int>> adjacency(joint_count);
    for (const auto& link : kSkeletonLinks) {
        const int u = link[0];
        const int v = link[1];
        if (u < 0 || v < 0 || u >= joint_count || v >= joint_count) {
            continue;
        }
        adjacency[u].push_back(v);
        adjacency[v].push_back(u);
    }

    for (auto& neighbors : adjacency) {
        std::sort(neighbors.begin(), neighbors.end());
        neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
    }

    for (int center = 0; center < joint_count; ++center) {
        const auto& neighbors = adjacency[center];
        if (neighbors.size() < 2) {
            continue;
        }
        for (size_t i = 0; i + 1 < neighbors.size(); ++i) {
            for (size_t j = i + 1; j < neighbors.size(); ++j) {
                JointAngle angle_item;
                angle_item.joint_a = neighbors[i];
                angle_item.joint_b = center;
                angle_item.joint_c = neighbors[j];

                float angle_deg = std::numeric_limits<float>::quiet_NaN();
                if (computeTripletAngle(kps2d[angle_item.joint_a],
                                        kps2d[angle_item.joint_b],
                                        kps2d[angle_item.joint_c],
                                        angle_deg)) {
                    angle_item.angle_deg = angle_deg;
                    angle_item.valid = true;
                }
                result.push_back(angle_item);
            }
        }
    }

    return result;
}
