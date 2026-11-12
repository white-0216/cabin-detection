#pragma once

#include <opencv2/opencv.hpp>
#include <string>

// Load { "scale": <float>, "shift": <float> } from YAML/JSON using OpenCV FileStorage.
// Returns true on success and fills scale/shift.
bool load_mono_calib(const std::string& path, float& scale, float& shift);

// Compute scale & shift aligning estimated depth to measured depth (single frame),
// using the same linear least-squares solution as MiDaS scale-shift alignment.
// depth_est, depth_meas: CV_32F, same size; valid if >0 and finite in depth_meas.
// Returns true if a valid solution exists.
bool compute_scale_shift_single(const cv::Mat& depth_est, const cv::Mat& depth_meas,
                                float& scale, float& shift);

// Calibrate estimated depth with preference:
// 1) if calib_path provided and load succeeds, use it;
// 2) else if measured depth available, compute per-frame scale/shift;
// 3) else fall back to scale=1, shift=0.
// Returns true when depth_est is non-empty and output is written.
bool calibrate_depth(const cv::Mat& depth_est, const cv::Mat& depth_meas,
                     const std::string& calib_path,
                     cv::Mat& depth_out, float& used_scale, float& used_shift);

// Save {scale, shift} to JSON/YAML via OpenCV FileStorage.
bool save_mono_calib(const std::string& path, float scale, float shift);
