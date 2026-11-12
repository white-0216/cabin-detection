#pragma once

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "person_pipeline.h"
#include "detection.h"

bool face_model_is_mtcnn_source(const std::string& model_hint);
bool build_aligned_face_crop_gray(const cv::Mat& gray, const std::vector<cv::Point2f>& landmarks, cv::Mat& out_crop);
cv::Rect person_face_search_roi(const cv::Rect& person_rect, const cv::Size& image_size);
bool detect_primary_face(const cv::Mat& bgr, const cv::Rect& person_rect,
                          const PersonPipeline::Config& cfg,
                          cv::Rect& out_face_bbox, float& out_face_score,
                          std::vector<cv::Point2f>* out_face_landmarks = nullptr);
