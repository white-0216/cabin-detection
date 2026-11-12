#pragma once

#include <vector>
#include <opencv2/opencv.hpp>

bool read_env_bool(const char* key, bool default_v);
float read_env_float(const char* key, float default_v);
int read_env_int(const char* key, int default_v);
bool parse_norm_rect_env(const char* key, cv::Rect2f& out_rect);
bool parse_norm_polygon_env(const char* key, std::vector<cv::Point2f>& out_poly);
std::vector<cv::Point2f> sanitize_norm_polygon(const std::vector<cv::Point2f>& poly);
std::vector<cv::Point2f> rect_to_polygon_norm(const cv::Rect2f& rect);
std::vector<cv::Point2f> rect_to_polygon_image(const cv::Rect& rect);
