#pragma once

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "fastestdet_types.h"

// RKNN 推理接口：输入 BGR 图像，内部完成 resize + 通道排列，输出 NMS 后的检测框。
// rknn_path: FastestDet 的 .rknn 模型
// labels: 可选类别名称（与模型类别数匹配）
// conf_th: 置信度阈值
// results: 输出检测结果
// save_path: 可选，保存可视化
// vis_out: 可选，返回可视化图
bool infer_fastestdet_rknn(const std::string& rknn_path,
                           const cv::Mat& bgr_image,
                           const std::vector<std::string>& labels,
                           float conf_th,
                           std::vector<FastestDet>& results,
                           const std::string& save_path = "",
                           cv::Mat* vis_out = nullptr);
