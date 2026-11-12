#pragma once

#include <opencv2/opencv.hpp>
#include <string>

// Preprocess IR to Lite-Mono normalized input (single-channel CV_32F in [0,1], resized to input_size).
bool preprocess_lite_mono_rknn_input(const cv::Mat& ir_raw,
                                     const cv::Size& input_size,
                                     cv::Mat& ir_norm_out);

// Run Lite-Mono RKNN on raw IR (single-channel). Input type/layout are inferred from RKNN attrs.
// target: rk3588/rk3576 or nullptr for host.
bool infer_lite_mono_rknn(const std::string& rknn_path,
                          const cv::Mat& ir_raw,
                          const cv::Size& input_size,
                          bool int8_input,
                          const char* target,
                          cv::Mat& depth_out,
                          bool stable_mode = false,
                          const std::string& depth_rknn_path = "");

// Run Lite-Mono RKNN on preprocessed normalized input (CV_32F [0,1], single-channel).
// output_size is the final depth image size.
bool infer_lite_mono_rknn_preprocessed(const std::string& rknn_path,
                                       const cv::Mat& ir_norm_resized,
                                       const cv::Size& output_size,
                                       bool int8_input,
                                       const char* target,
                                       cv::Mat& depth_out,
                                       bool stable_mode = false,
                                       double external_preprocess_ms = 0.0,
                                       const std::string& depth_rknn_path = "");
