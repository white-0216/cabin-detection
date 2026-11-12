#ifndef RTMPOSE_RKNN_H
#define RTMPOSE_RKNN_H

#include <array>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include "rknn_api.h"


struct MetaPoseRknn
{
    cv::Size ori_shape;
    cv::Size input_shape;
    float ratio = 1.0f;
    cv::Point2f center;
    float padding = 1.5f;
    int simcc_split_ratio = 2;
    bool to_rgb = true;
    int joint_num = 17;
};


class RTMPoseRKNN
{
public:
    RTMPoseRKNN();
    ~RTMPoseRKNN();

    bool loadModel(const std::string& modelPath);
    std::vector<cv::Point2f> infer(const cv::Mat& image, const std::vector<float>& bbox,
                                   float keypointThreshold);

    cv::Mat dataPreprocess(const cv::Mat& image, const std::vector<float>& bbox);
    void drawPoseResults(cv::Mat& image, const std::vector<std::vector<cv::Point2f>>& allKeypoints);
    bool savePoseResult(const cv::Mat& poseImage, const std::string& poseOutPath);

    int getJointNum() const { return meta_.joint_num; }
    bool isLoaded() const { return model_loaded_; }
    void setPadding(float padding) { meta_.padding = padding; }
    void setSimccSplitRatio(int ratio) { meta_.simcc_split_ratio = ratio; }

private:
    bool queryModelInfo();
    void release();
    int getSimccLength(const rknn_tensor_attr& attr, int jointNum) const;

    MetaPoseRknn meta_;
    rknn_context ctx_ = 0;
    bool model_loaded_ = false;

    rknn_tensor_attr input_attr_{};
    rknn_tensor_attr output_attr_x_{};
    rknn_tensor_attr output_attr_y_{};
    int out_x_index_ = 0;
    int out_y_index_ = 1;
    int input_w_ = 0;
    int input_h_ = 0;
    bool use_imagenet_norm_ = false;

    const std::vector<std::array<int, 3>> KEYPOINT_COLORS = {
        {51, 153, 255}, {51, 153, 255}, {51, 153, 255}, {51, 153, 255}, {51, 153, 255},
        {0, 255, 0},    {255, 128, 0},  {0, 255, 0},    {255, 128, 0},  {0, 255, 0},
        {255, 128, 0},  {0, 255, 0},    {255, 128, 0},  {0, 255, 0},    {255, 128, 0},
        {0, 255, 0},    {255, 128, 0}
    };

    const std::vector<std::array<int, 3>> SKELETON_LINK_COLORS = {
        {0, 255, 0},   {0, 255, 0},   {255, 128, 0}, {255, 128, 0}, {51, 153, 255},
        {51, 153, 255},{51, 153, 255},{51, 153, 255},{0, 255, 0},   {255, 128, 0},
        {0, 255, 0},   {255, 128, 0}, {51, 153, 255},{51, 153, 255},{51, 153, 255},
        {51, 153, 255},{51, 153, 255},{51, 153, 255},{51, 153, 255}
    };
};


#endif
