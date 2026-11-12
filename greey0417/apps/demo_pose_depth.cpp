#include <iostream>
#include <filesystem>
#include <optional>
#include <fstream>
#include <algorithm>
#include <opencv2/opencv.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/calib3d.hpp>

#include "rtmdetection.h"
#include "rtmpose.h"

struct CameraParam {
    double fx{505.163}, fy{505.077}, cx{520.519}, cy{521.047};
    double k1{19.5157}, k2{12.6314}, k3{0.619415}, k4{19.7907}, k5{19.2669}, k6{3.34924};
    double p1{7.62024e-05}, p2{7.50787e-06};
    double depth_scale{1.0};
};

const CameraParam kCam;

std::vector<std::string> listFiles(const std::string& folder, const std::string& pattern) {
    std::vector<std::string> files;
    cv::glob(folder + "/" + pattern, files, false);
    return files;
}

std::string stem(const std::string& path) {
    return std::filesystem::path(path).stem().string();
}

std::optional<cv::Mat> loadDepth(const std::string& depthDir, const std::string& name) {
    static const std::vector<std::string> exts{".png", ".tiff", ".tif", ".exr"};
    for(const auto& e : exts) {
        auto p = std::filesystem::path(depthDir) / (name + e);
        if(std::filesystem::exists(p)) {
            cv::Mat d = cv::imread(p.string(), cv::IMREAD_UNCHANGED);
            if(!d.empty() && d.type() == CV_16UC1) return d;
        }
    }
    return std::nullopt;
}

std::optional<cv::Mat> loadIR(const std::string& irDir, const std::string& name) {
    static const std::vector<std::string> exts{".png", ".tiff", ".tif"};
    for(const auto& e : exts) {
        auto p = std::filesystem::path(irDir) / (name + e);
        if(!std::filesystem::exists(p)) continue;
        cv::Mat ir = cv::imread(p.string(), cv::IMREAD_UNCHANGED);
        if(ir.empty()) continue;
        cv::Mat ir_f;
        ir.convertTo(ir_f, CV_32F);
        cv::Mat flat = ir_f.reshape(1, 1);
        cv::Mat sorted;
        cv::sort(flat, sorted, cv::SORT_ASCENDING);
        int total = sorted.cols;
        int idx_lo = std::clamp(static_cast<int>(0.02 * total), 0, total - 1);
        int idx_hi = std::clamp(static_cast<int>(0.98 * total), 0, total - 1);
        float lo = sorted.at<float>(0, idx_lo);
        float hi = sorted.at<float>(0, idx_hi);
        if(hi - lo < 1e-6f) return std::nullopt;
        ir_f = (ir_f - lo) / (hi - lo);
        cv::min(ir_f, 1.0, ir_f);
        cv::max(ir_f, 0.0, ir_f);
        cv::Mat ir8;
        ir_f.convertTo(ir8, CV_8U, 255.0);
        cv::Mat ir_bgr;
        cv::cvtColor(ir8, ir_bgr, cv::COLOR_GRAY2BGR);
        return ir_bgr;
    }
    return std::nullopt;
}

std::vector<cv::Point3f> keypointsTo3D(const std::vector<cv::Point2f>& kps,
                                       const cv::Mat& depth,
                                       const CameraParam& cam) {
    const cv::Mat K = (cv::Mat_<double>(3,3) << cam.fx, 0, cam.cx,
                                                0, cam.fy, cam.cy,
                                                0, 0, 1);
    const cv::Mat dist = (cv::Mat_<double>(1,8) << cam.k1, cam.k2, cam.p1, cam.p2,
                                                   cam.k3, cam.k4, cam.k5, cam.k6);
    auto sampleDepth = [&](int x, int y)->uint16_t {
        if(x < 0 || y < 0 || x >= depth.cols || y >= depth.rows) return 0;
        uint16_t d = depth.at<uint16_t>(y, x);
        if(d != 0) return d;
        const int r = 2;
        for(int dy=-r; dy<=r; ++dy) {
            int yy = y+dy;
            if(yy < 0 || yy >= depth.rows) continue;
            const uint16_t* row = depth.ptr<uint16_t>(yy);
            for(int dx=-r; dx<=r; ++dx) {
                int xx = x+dx;
                if(xx < 0 || xx >= depth.cols) continue;
                if(row[xx]!=0) return row[xx];
            }
        }
        return 0;
    };

    std::vector<cv::Point3f> out(kps.size(),
        {std::numeric_limits<float>::quiet_NaN(),
         std::numeric_limits<float>::quiet_NaN(),
         std::numeric_limits<float>::quiet_NaN()});

    for(size_t i = 0; i < kps.size(); ++i) {
        const auto& p = kps[i];
        if(!std::isfinite(p.x) || !std::isfinite(p.y)) continue;
        cv::Point2f pu;
        std::vector<cv::Point2f> src{p}, dst;
        cv::undistortPoints(src, dst, K, dist, cv::noArray(), K);
        pu = dst.front();
        double xn = (pu.x - cam.cx) / cam.fx;
        double yn = (pu.y - cam.cy) / cam.fy;
        int x = static_cast<int>(std::round(pu.x));
        int y = static_cast<int>(std::round(pu.y));
        uint16_t d = sampleDepth(x, y);
        if(d == 0) continue;
        double z = static_cast<double>(d) * cam.depth_scale;
        out[i] = cv::Point3f(static_cast<float>(xn * z),
                             static_cast<float>(yn * z),
                             static_cast<float>(z));
    }
    return out;
}

float distanceMm(const cv::Point3f& a, const cv::Point3f& b) {
    if(!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) ||
       !std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.z)) return -1.f;
    return cv::norm(a - b);
}

int main() {
    const std::string irDir = PROJECT_SOURCE_DIR "/data/ir";
    const std::string depthDir = PROJECT_SOURCE_DIR "/data/depth";
    const std::string detSavePath  = PROJECT_SOURCE_DIR "/outputs/det";
    const std::string poseSavePath = PROJECT_SOURCE_DIR "/outputs/pose";

    RTMdetection rtmDet;
    RTMpose      rtmPose;

    const std::string modelBase = PROJECT_SOURCE_DIR "/models/rtmpose";
    std::string rtmdetPath  = modelBase + "/rtmdet-ort/rtmdet-nano/end2end.onnx";
    std::string rtmposePath = modelBase + "/rtmpose-ort/rtmpose-mm/end2end.onnx";

    if (!rtmDet.loadModel(rtmdetPath) || !rtmPose.loadModel(rtmposePath)) {
        std::cerr << "Failed to load ONNX models." << std::endl;
        return -1;
    }

    const float score_thr = 0.3f;
    const float nms_thr   = 0.3f;
    const float kpt_thr   = 0.3f;

    std::filesystem::create_directories(detSavePath);
    std::filesystem::create_directories(poseSavePath);

    std::vector<std::string> irPaths = listFiles(irDir, "*.png");
    auto tifs = listFiles(irDir, "*.tiff");
    auto tifs2 = listFiles(irDir, "*.tif");
    irPaths.insert(irPaths.end(), tifs.begin(), tifs.end());
    irPaths.insert(irPaths.end(), tifs2.begin(), tifs2.end());

    int idx = 0;
    for(const auto& ipath : irPaths) {
        auto ir = loadIR(irDir, stem(ipath));
        if(!ir) { std::cerr << "bad IR: " << ipath << std::endl; continue; }
        cv::Mat color = *ir;
        auto depthOpt = loadDepth(depthDir, stem(ipath));
        if(!depthOpt) { std::cerr << "no depth for " << ipath << std::endl; continue; }
        cv::Mat depth = *depthOpt;
        if(color.size() != depth.size())
            cv::resize(color, color, depth.size(), 0, 0, cv::INTER_LINEAR);

        auto det_results = rtmDet.rtmDetection(color, score_thr, nms_thr);
        cv::Mat det_vis = color.clone();
        rtmDet.drawDetResults(det_vis, det_results);

        std::vector<std::vector<cv::Point2f>> allKps2d;
        std::vector<std::vector<cv::Point3f>> allKps3d;
        for(const auto& bbox : det_results) {
            auto kps = rtmPose.rtmPose(color, bbox, kpt_thr);
            if(kps.size() != rtmPose.getJointNum()) continue;
            auto kps3d = keypointsTo3D(kps, depth, kCam);
            allKps2d.push_back(kps);
            allKps3d.push_back(kps3d);
            float dist = distanceMm(kps3d[5], kps3d[6]);
            std::cout << "[Distance] " << stem(ipath) << " shoulder: " << dist << " mm" << std::endl;
        }

        cv::Mat pose_vis = color.clone();
        if(!allKps2d.empty()) {
            rtmPose.drawPoseResults(pose_vis, allKps2d);
        }

        cv::imwrite(detSavePath + "/det_" + stem(ipath) + ".jpg", det_vis);
        cv::imwrite(poseSavePath + "/pose_" + stem(ipath) + ".jpg", pose_vis);
        std::cout << "Processed " << ipath << " (" << ++idx << "/" << irPaths.size() << ")\n";
    }
    return 0;
}
