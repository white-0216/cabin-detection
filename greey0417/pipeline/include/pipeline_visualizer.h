#pragma once

#include <vector>
#include <opencv2/opencv.hpp>

struct PersonResult;

class PipelineVisualizer {
public:
    static void draw(const std::vector<PersonResult>& results,
                     const cv::Mat& frame,
                     cv::Mat& vis);
};
