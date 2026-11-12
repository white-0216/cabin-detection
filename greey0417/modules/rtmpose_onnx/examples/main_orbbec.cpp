#include <iostream>
#include <iomanip>
#include <sstream>
#include <chrono>
#include <vector>
#include <limits>
#include <cmath>
#include <ctime>

#include <opencv2/opencv.hpp>
#include <opencv2/imgcodecs.hpp>

#include <libobsensor/ObSensor.hpp>
#include "libobsensor/hpp/Utils.hpp"

#include "rtmdetection.h"
#include "rtmpose.h"

namespace {
const std::vector<std::string> kJointNames = {
    "Nose",          "Left Eye",   "Right Eye", "Left Ear",  "Right Ear",
    "Left Shoulder", "Right Shoulder", "Left Elbow", "Right Elbow", "Left Wrist",
    "Right Wrist",   "Left Hip",   "Right Hip", "Left Knee", "Right Knee",
    "Left Ankle",    "Right Ankle"};

struct JointPair {
    int a = 5; // default: left shoulder
    int b = 6; // default: right shoulder
};

cv::Mat frameToBgr(const std::shared_ptr<ob::Frame>& colorFrame) {
    if(!colorFrame) {
        return {};
    }
    auto videoFrame = colorFrame->as<ob::VideoFrame>();
    if(!videoFrame) {
        return {};
    }

    const int width  = videoFrame->getWidth();
    const int height = videoFrame->getHeight();
    const auto fmt   = videoFrame->getFormat();
    const auto* data = static_cast<const uint8_t*>(colorFrame->getData());
    if(!data || width <= 0 || height <= 0) {
        return {};
    }

    cv::Mat bgr;
    switch(fmt) {
    case OB_FORMAT_BGR: {
        cv::Mat view(height, width, CV_8UC3, const_cast<uint8_t*>(data));
        bgr = view.clone();
        break;
    }
    case OB_FORMAT_RGB: {
        cv::Mat view(height, width, CV_8UC3, const_cast<uint8_t*>(data));
        cv::cvtColor(view, bgr, cv::COLOR_RGB2BGR);
        break;
    }
    case OB_FORMAT_BGRA: {
        cv::Mat view(height, width, CV_8UC4, const_cast<uint8_t*>(data));
        cv::cvtColor(view, bgr, cv::COLOR_BGRA2BGR);
        break;
    }
    default:
        std::cerr << "Unsupported color format from sensor: " << fmt << std::endl;
        return {};
    }
    return bgr;
}

std::vector<cv::Point3f> mapKeypointsTo3D(const std::vector<cv::Point2f>& keypoints,
                                          const std::shared_ptr<ob::PointsFrame>& pointsFrame) {
    const cv::Point3f invalid(std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::quiet_NaN());
    std::vector<cv::Point3f> keypoints3d(keypoints.size(), invalid);

    if(!pointsFrame) {
        return keypoints3d;
    }

    const auto* data = reinterpret_cast<const OBColorPoint*>(pointsFrame->getData());
    if(!data) {
        return keypoints3d;
    }

    const uint32_t width  = pointsFrame->getWidth();
    const uint32_t height = pointsFrame->getHeight();
    const float scale     = pointsFrame->getCoordinateValueScale(); // convert to millimeters

    for(size_t i = 0; i < keypoints.size(); ++i) {
        const auto& kp = keypoints[i];
        if(!std::isfinite(kp.x) || !std::isfinite(kp.y)) {
            continue;
        }
        int x = static_cast<int>(std::round(kp.x));
        int y = static_cast<int>(std::round(kp.y));
        if(x < 0 || y < 0 || x >= static_cast<int>(width) || y >= static_cast<int>(height)) {
            continue;
        }
        size_t idx      = static_cast<size_t>(y) * width + static_cast<size_t>(x);
        const auto& pt  = data[idx];
        if(!std::isfinite(pt.z) || std::fabs(pt.z) < 1e-6f) {
            continue;
        }
        keypoints3d[i] = cv::Point3f(pt.x * scale, pt.y * scale, pt.z * scale);
    }
    return keypoints3d;
}

float distanceMm(const std::vector<cv::Point3f>& keypoints3d, int a, int b) {
    if(a < 0 || b < 0 || a >= static_cast<int>(keypoints3d.size()) || b >= static_cast<int>(keypoints3d.size())) {
        return -1.f;
    }
    const auto& p1 = keypoints3d[a];
    const auto& p2 = keypoints3d[b];
    if(!std::isfinite(p1.x) || !std::isfinite(p1.y) || !std::isfinite(p1.z) ||
       !std::isfinite(p2.x) || !std::isfinite(p2.y) || !std::isfinite(p2.z)) {
        return -1.f;
    }
    return cv::norm(p1 - p2);
}

void drawDistance(cv::Mat& image,
                  const std::vector<cv::Point2f>& keypoints,
                  int a,
                  int b,
                  float dist_mm) {
    if(dist_mm <= 0 || a >= static_cast<int>(keypoints.size()) || b >= static_cast<int>(keypoints.size())) {
        return;
    }
    if(!std::isfinite(keypoints[a].x) || !std::isfinite(keypoints[a].y) ||
       !std::isfinite(keypoints[b].x) || !std::isfinite(keypoints[b].y)) {
        return;
    }

    const cv::Point2f mid = (keypoints[a] + keypoints[b]) * 0.5f;
    const float dist_m    = dist_mm / 1000.f;
    std::string text      = cv::format("d(%s-%s)=%.1f mm / %.3f m",
                                       kJointNames[a].c_str(),
                                       kJointNames[b].c_str(),
                                       dist_mm,
                                       dist_m);

    cv::line(image, keypoints[a], keypoints[b], cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
    cv::putText(image, text, mid + cv::Point2f(0, -10), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(0, 255, 0), 2);
}

JointPair askJointPairFromUser() {
    JointPair pair;
    std::cout << "当前可用关节点索引 (COCO 17 点):" << std::endl;
    for(size_t i = 0; i < kJointNames.size(); ++i) {
        std::cout << "  " << std::setw(2) << i << ": " << kJointNames[i] << (i % 4 == 3 ? "\n" : "   ");
    }
    std::cout << "\n默认测距: " << kJointNames[pair.a] << "(" << pair.a << ") <-> "
              << kJointNames[pair.b] << "(" << pair.b << ")" << std::endl;
    std::cout << "输入两个关节索引（空格分隔，直接回车使用默认）: ";

    std::string line;
    if(std::getline(std::cin, line)) {
        std::istringstream iss(line);
        int a = pair.a, b = pair.b;
        if(iss >> a >> b) {
            if(a >= 0 && a < static_cast<int>(kJointNames.size()) &&
               b >= 0 && b < static_cast<int>(kJointNames.size())) {
                pair.a = a;
                pair.b = b;
            }
            else {
                std::cout << "输入超出范围，沿用默认测距关节。" << std::endl;
            }
        }
    }
    return pair;
}

std::string timestampedPlyName() {
    auto now       = std::chrono::system_clock::now();
    auto now_time  = std::chrono::system_clock::to_time_t(now);
    auto millis    = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
    std::tm tm_now{};
    localtime_r(&now_time, &tm_now);

    std::ostringstream oss;
    oss << "pointcloud_" << std::put_time(&tm_now, "%Y%m%d_%H%M%S") << "_" << std::setw(3) << std::setfill('0') << millis << ".ply";
    return oss.str();
}
} // namespace

int main() try {
    RTMdetection rtmDet;
    RTMpose      rtmPose;

    const std::string rtmdetPath  = "./rtmdet-ort/rtmdet-nano/end2end.onnx";
    const std::string rtmposePath = "./rtmpose-ort/rtmpose-mm/end2end.onnx";

    if(!rtmDet.loadModel(rtmdetPath) || !rtmPose.loadModel(rtmposePath)) {
        std::cerr << "Failed to load detection or pose model." << std::endl;
        return -1;
    }

    // Configure Orbbec pipeline
    auto config = std::make_shared<ob::Config>();
    config->enableVideoStream(OB_STREAM_DEPTH, OB_WIDTH_ANY, OB_HEIGHT_ANY, OB_FPS_ANY, OB_FORMAT_ANY);
    config->enableVideoStream(OB_STREAM_COLOR, OB_WIDTH_ANY, OB_HEIGHT_ANY, OB_FPS_ANY, OB_FORMAT_BGR);
    config->setFrameAggregateOutputMode(OB_FRAME_AGGREGATE_OUTPUT_ALL_TYPE_FRAME_REQUIRE);

    auto pipeline = std::make_shared<ob::Pipeline>();
    pipeline->enableFrameSync();
    pipeline->start(config);

    auto align      = std::make_shared<ob::Align>(OB_STREAM_COLOR);  // align depth to color
    auto pointCloud = std::make_shared<ob::PointCloudFilter>();
    pointCloud->setCreatePointFormat(OB_FORMAT_RGB_POINT);

    const JointPair jointPair = askJointPairFromUser();
    std::cout << "测距关节: " << kJointNames[jointPair.a] << " 与 " << kJointNames[jointPair.b] << std::endl;

    const float score_thr = 0.3f;
    const float nms_thr   = 0.3f;
    const float kpt_thr   = 0.3f;

    std::cout << "按 q / ESC 退出，按 p 保存当前帧点云为 PLY。" << std::endl;

    while(true) {
        auto frameset = pipeline->waitForFrameset(1000);
        if(!frameset) {
            continue;
        }

        auto alignedFrameset = align->process(frameset);
        auto colorFrame      = alignedFrameset->getFrame(OB_FRAME_COLOR);
        auto depthFrame      = alignedFrameset->getFrame(OB_FRAME_DEPTH);

        if(!colorFrame || !depthFrame) {
            continue;
        }

        cv::Mat bgrFrame = frameToBgr(colorFrame);
        if(bgrFrame.empty()) {
            std::cerr << "Empty color frame." << std::endl;
            continue;
        }

        cv::Mat render = bgrFrame.clone();
        auto det_results = rtmDet.rtmDetection(bgrFrame, score_thr, nms_thr);

        auto pointCloudFrame = pointCloud->process(alignedFrameset);
        auto pointsFrame     = pointCloudFrame ? pointCloudFrame->as<ob::PointsFrame>() : nullptr;

        std::vector<std::vector<cv::Point2f>> allKeypoints2d;
        for(const auto& bbox : det_results) {
            auto keypoints2d = rtmPose.rtmPose(bgrFrame, bbox, kpt_thr);
            if(keypoints2d.size() != rtmPose.getJointNum()) {
                continue;
            }
            auto keypoints3d = mapKeypointsTo3D(keypoints2d, pointsFrame);

            float dist_mm = distanceMm(keypoints3d, jointPair.a, jointPair.b);

            allKeypoints2d.push_back(keypoints2d);
            drawDistance(render, keypoints2d, jointPair.a, jointPair.b, dist_mm);
        }

        if(!det_results.empty()) {
            rtmDet.drawDetResults(render, det_results);
        }
        if(!allKeypoints2d.empty()) {
            rtmPose.drawPoseResults(render, allKeypoints2d);
        }

        cv::imshow("RTMPose + PointCloud", render);
        char key = static_cast<char>(cv::waitKey(1));
        if(key == 27 || key == 'q' || key == 'Q') {
            break;
        }
        if((key == 'p' || key == 'P') && pointCloudFrame) {
            const std::string fileName = timestampedPlyName();
            if(ob::PointCloudHelper::savePointcloudToPly(fileName.c_str(), pointCloudFrame, false, false, 50)) {
                std::cout << "点云已保存: " << fileName << std::endl;
            }
            else {
                std::cerr << "点云保存失败" << std::endl;
            }
        }
    }

    pipeline->stop();
    return 0;
}
catch(const ob::Error& e) {
    std::cerr << "Orbbec SDK Error:\n"
              << "  function: " << e.getFunction() << "\n"
              << "  args:     " << e.getArgs() << "\n"
              << "  message:  " << e.what() << "\n"
              << "  type:     " << e.getExceptionType() << std::endl;
    return -1;
}
catch(const std::exception& e) {
    std::cerr << "Unhandled exception: " << e.what() << std::endl;
    return -1;
}
