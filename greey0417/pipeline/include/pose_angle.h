#pragma once

#include <opencv2/core.hpp>
#include <vector>

#include "detection.h"

// Build all adjacent joint triplets from the RTMPose skeleton and compute
// the included angle at the middle joint (joint_b) in degrees.
std::vector<JointAngle> computeAdjacentJointAngles(const std::vector<cv::Point2f>& kps2d);
