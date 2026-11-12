#pragma once

#include <opencv2/opencv.hpp>
#include <string>

// Preprocess IR to Lite-Mono normalized input (single-channel CV_32F in [0,1], resized to input_size).
bool preprocess_lite_mono_onnx_input(const cv::Mat& ir_raw,
                                     const cv::Size& input_size,
                                     cv::Mat& ir_norm_out);

// Run Lite-Mono ONNX on a raw IR image (single-channel, any depth/scale).
// input_size: model input HxW
// Outputs CV_32FC1 depth map in meters (inverse of disparity), resized to original IR size.
bool infer_lite_mono_onnx(const std::string& onnx_path,
                          const cv::Mat& ir_raw,
                          const cv::Size& input_size,
                          cv::Mat& depth_out);

// Run Lite-Mono ONNX on preprocessed normalized input (CV_32F [0,1], single-channel).
// output_size is the final depth image size.
bool infer_lite_mono_onnx_preprocessed(const std::string& onnx_path,
                                       const cv::Mat& ir_norm_resized,
                                       const cv::Size& output_size,
                                       cv::Mat& depth_out,
                                       double external_preprocess_ms = 0.0);
