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

namespace {
struct CameraParam {
    double fx{505.163}, fy{505.077}, cx{520.519}, cy{521.047};
    double k1{19.5157}, k2{12.6314}, k3{0.619415}, k4{19.7907}, k5{19.2669}, k6{3.34924};
    double p1{7.62024e-05}, p2{7.50787e-06};
    double depth_scale{1.0}; // raw depth * depth_scale => z (mm)
    cv::Size alignedSize{1024, 1024}; // target size after align (color=depth)
};

const CameraParam kCam; // use provided intrinsics/distortion

std::vector<std::string> listFiles(const std::string& folder, const std::string& pattern) {
    std::vector<std::string> files;
    cv::glob(folder + "/" + pattern, files, false);
    return files;
}

std::string stem(const std::string& path) {
    return std::filesystem::path(path).stem().string();
}

std::optional<cv::Mat> loadDepthPair(const std::string& depthDir,
                                     const std::string& baseName) {
    static const std::vector<std::string> exts{".png", ".tiff", ".tif", ".exr"};
    for(const auto& ext : exts) {
        auto p = std::filesystem::path(depthDir) / (baseName + ext);
        if(std::filesystem::exists(p)) {
            cv::Mat depth = cv::imread(p.string(), cv::IMREAD_UNCHANGED);
            if(depth.empty() || depth.type() != CV_16UC1) {
                std::cerr << "Depth load failed or not 16UC1: " << p << std::endl;
                return std::nullopt;
            }
            return depth;
        }
    }
    std::cerr << "Depth file not found for " << baseName << std::endl;
    return std::nullopt;
}

std::optional<cv::Mat> loadIRAsBGR(const std::string& irDir,
                                   const std::string& baseName) {
    static const std::vector<std::string> exts{".png", ".tiff", ".tif"};
    for(const auto& ext : exts) {
        auto p = std::filesystem::path(irDir) / (baseName + ext);
        if(!std::filesystem::exists(p)) continue;
        cv::Mat ir = cv::imread(p.string(), cv::IMREAD_UNCHANGED);
        if(ir.empty()) continue;

        // contrast stretch using 2/98 percentile (per-frame)
        cv::Mat ir_f;
        ir.convertTo(ir_f, CV_32F);
        cv::Mat flat = ir_f.reshape(1, 1); // 1 x (w*h)
        cv::Mat sorted;
        cv::sort(flat, sorted, cv::SORT_ASCENDING);
        const int total = sorted.cols;
        int idx_lo = static_cast<int>(0.02 * total);
        int idx_hi = static_cast<int>(0.98 * total);
        idx_lo = std::clamp(idx_lo, 0, total - 1);
        idx_hi = std::clamp(idx_hi, 0, total - 1);
        float lo = sorted.at<float>(0, idx_lo);
        float hi = sorted.at<float>(0, idx_hi);
        if(hi - lo < 1e-6f) return std::nullopt;
        cv::Mat ir_norm;
        ir_f = (ir_f - lo) / (hi - lo);
        cv::min(ir_f, 1.0, ir_f);
        cv::max(ir_f, 0.0, ir_f);
        ir_f.convertTo(ir_norm, CV_8U, 255.0);

        cv::Mat ir_bgr;
        cv::cvtColor(ir_norm, ir_bgr, cv::COLOR_GRAY2BGR);
        return ir_bgr;
    }
    return std::nullopt;
}

cv::Point2f undistortPixel(const cv::Point2f& pt,
                           const cv::Mat& K,
                           const cv::Mat& dist) {
    std::vector<cv::Point2f> src{pt}, dst;
    cv::undistortPoints(src, dst, K, dist, cv::noArray(), K);
    return dst.front();
}

std::vector<cv::Point3f> keypointsTo3D(const std::vector<cv::Point2f>& kps,
                                       const cv::Mat& depth,
                                       const CameraParam& cam) {
    // intrinsics (aligned color == depth)
    const cv::Mat K = (cv::Mat_<double>(3,3) << cam.fx, 0, cam.cx,
                                                0, cam.fy, cam.cy,
                                                0, 0, 1);
    const cv::Mat dist = (cv::Mat_<double>(1,8) << cam.k1, cam.k2, cam.p1, cam.p2,
                                                   cam.k3, cam.k4, cam.k5, cam.k6);

    auto sampleDepth = [&](int x, int y)->uint16_t {
        if(x < 0 || y < 0 || x >= depth.cols || y >= depth.rows) return 0;
        uint16_t d = depth.at<uint16_t>(y, x);
        if(d != 0) return d;
        // search 5x5 neighborhood for nearest non-zero
        const int r = 20000;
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

    const int w = depth.cols, h = depth.rows;
    for(size_t i = 0; i < kps.size(); ++i) {
        const auto& p = kps[i];
        if(!std::isfinite(p.x) || !std::isfinite(p.y)) continue;
        cv::Point2f pu = undistortPixel(p, K, dist);
        double xn = (pu.x - cam.cx) / cam.fx;
        double yn = (pu.y - cam.cy) / cam.fy;
        int x = static_cast<int>(std::round(pu.x));
        int y = static_cast<int>(std::round(pu.y));
        if(x < 0 || y < 0 || x >= w || y >= h) continue;
        uint16_t d = sampleDepth(x, y);
        if(d == 0) continue;

        double z = static_cast<double>(d) * cam.depth_scale; // mm
        double X = xn * z;
        double Y = yn * z;
        out[i] = cv::Point3f(static_cast<float>(X),
                             static_cast<float>(Y),
                             static_cast<float>(z));
    }
    return out;
}

float distanceMm(const cv::Point3f& a, const cv::Point3f& b) {
    if(!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) ||
       !std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.z)) {
        return -1.f;
    }
    return cv::norm(a - b);
}

void savePose3D(const std::string& base,
                const std::vector<std::vector<cv::Point3f>>& persons3d,
                const std::vector<std::vector<cv::Point2f>>& persons2d,
                const std::vector<std::vector<uint16_t>>& personsDepth) {
    std::filesystem::create_directories("output_pose3d");
    std::string path = "output_pose3d/pose3d_" + base + ".txt";
    std::ofstream ofs(path);
    if(!ofs) {
        std::cerr << "Failed to write 3D joints: " << path << std::endl;
        return;
    }
    ofs << "# person joint x_mm y_mm z_mm u_px v_px depth_raw\n";
    for(size_t pid=0; pid<persons3d.size(); ++pid) {
        const auto& j3d = persons3d[pid];
        const auto& j2d = persons2d[pid];
        const auto& jd  = personsDepth[pid];
        for(size_t j=0; j<j3d.size(); ++j) {
            ofs << pid << " " << j << " "
                << (std::isfinite(j3d[j].x)?j3d[j].x:std::numeric_limits<float>::quiet_NaN()) << " "
                << (std::isfinite(j3d[j].y)?j3d[j].y:std::numeric_limits<float>::quiet_NaN()) << " "
                << (std::isfinite(j3d[j].z)?j3d[j].z:std::numeric_limits<float>::quiet_NaN()) << " "
                << (std::isfinite(j2d[j].x)?j2d[j].x:std::numeric_limits<float>::quiet_NaN()) << " "
                << (std::isfinite(j2d[j].y)?j2d[j].y:std::numeric_limits<float>::quiet_NaN()) << " "
                << jd[j] << "\n";
        }
    }
    ofs.close();
    std::cout << "[Pose3D] saved joints: " << path << std::endl;
}

void saveDepthAsPly(const cv::Mat& depth, const CameraParam& cam,
                    const std::string& plyPath) {
    const int w = depth.cols, h = depth.rows;
    const cv::Mat K = (cv::Mat_<double>(3,3) << cam.fx, 0, cam.cx,
                                               0, cam.fy, cam.cy,
                                               0, 0, 1);
    const cv::Mat dist = (cv::Mat_<double>(1,8) << cam.k1, cam.k2, cam.p1, cam.p2,
                                                  cam.k3, cam.k4, cam.k5, cam.k6);

    // Count valid points
    size_t valid = 0;
    for(int y=0; y<h; ++y) {
        const uint16_t* row = depth.ptr<uint16_t>(y);
        for(int x=0; x<w; ++x) if(row[x] != 0) ++valid;
    }

    std::ofstream ofs(plyPath);
    if(!ofs) {
        std::cerr << "Failed to open ply for write: " << plyPath << std::endl;
        return;
    }
    ofs << "ply\nformat ascii 1.0\n";
    ofs << "element vertex " << valid << "\n";
    ofs << "property float x\nproperty float y\nproperty float z\nend_header\n";

    for(int y=0; y<h; ++y) {
        const uint16_t* row = depth.ptr<uint16_t>(y);
        for(int x=0; x<w; ++x) {
            uint16_t d = row[x];
            if(d == 0) continue;
            cv::Point2f pu = undistortPixel(cv::Point2f(static_cast<float>(x), static_cast<float>(y)), K, dist);
            double z = static_cast<double>(d) * cam.depth_scale;
            double X = (pu.x - cam.cx) / cam.fx * z;
            double Y = (pu.y - cam.cy) / cam.fy * z;
            ofs << static_cast<float>(X) << " " << static_cast<float>(Y) << " " << static_cast<float>(z) << "\n";
        }
    }
    ofs.close();
    std::cout << "[PLY] saved depth cloud: " << plyPath << std::endl;
}

void annotateDistance(cv::Mat& img,
                      const std::vector<cv::Point2f>& kps,
                      int ia, int ib, float dist_mm) {
    if(dist_mm <= 0) return;
    if(ia >= kps.size() || ib >= kps.size()) return;
    if(!std::isfinite(kps[ia].x) || !std::isfinite(kps[ia].y) ||
       !std::isfinite(kps[ib].x) || !std::isfinite(kps[ib].y)) return;
    cv::line(img, kps[ia], kps[ib], cv::Scalar(0,255,255), 4, cv::LINE_AA);
    std::string txt = cv::format("d[%d-%d]=%.1f mm (%.3f m)", ia, ib, dist_mm, dist_mm/1000.0f);
    cv::putText(img, txt, (kps[ia]+kps[ib])*0.5f + cv::Point2f(0,-10),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0,255,0), 2);
}
} // namespace

int main() {
    // Paths (configured via CMake definitions; default to repository data/ & outputs/)
    const std::string baseData =
#ifdef DATA_DIR
        std::string(DATA_DIR);
#else
        std::string("./data");
#endif
    const std::string baseOut =
#ifdef OUTPUT_DIR
        std::string(OUTPUT_DIR);
#else
        std::string("./outputs");
#endif
    const std::string colorDir    = baseData + "/ir";      // IR images
    const std::string depthDir    = baseData + "/depth";   // aligned depth
    const std::string detSavePath  = baseOut + "/det";
    const std::string poseSavePath = baseOut + "/pose";

    // Create RTMdetection & RTMpose
    RTMdetection rtmDet;
    RTMpose      rtmPose;

    const std::string modelBase =
#ifdef MODEL_DIR
        std::string(MODEL_DIR);
#else
        std::string("./models/rtmpose"); // fallback: relative to working dir
#endif

    const std::string rtmdetPath  = modelBase + "/rtmdet-ort/rtmdet-nano/end2end.onnx";
    const std::string rtmposePath = modelBase + "/rtmpose-ort/rtmpose-mm/end2end.onnx";

    if (!rtmDet.loadModel(rtmdetPath) || !rtmPose.loadModel(rtmposePath)) {
        std::cerr << "Failed to load ONNX models." << std::endl;
        return -1;
    }

    // thresholds
    const float score_thr = 0.3f;
    const float nms_thr   = 0.3f;
    const float kpt_thr   = 0.3f;

    std::filesystem::create_directories(detSavePath);
    std::filesystem::create_directories(poseSavePath);

    // Collect IR images
    std::vector<std::string> colorPaths = listFiles(colorDir, "*.png");
    std::vector<std::string> tifs = listFiles(colorDir, "*.tiff");
    std::vector<std::string> tifs2 = listFiles(colorDir, "*.tif");
    colorPaths.insert(colorPaths.end(), tifs.begin(), tifs.end());
    colorPaths.insert(colorPaths.end(), tifs2.begin(), tifs2.end());

    int idx = 0;
    for(const auto& cpath : colorPaths) {
        auto ir = loadIRAsBGR(colorDir, stem(cpath));
        if(!ir) {
            std::cerr << "Skip bad IR image: " << cpath << std::endl;
            continue;
        }
        cv::Mat color = *ir;

        auto depthOpt = loadDepthPair(depthDir, stem(cpath));
        if(!depthOpt) {
            continue;
        }
        cv::Mat depth = *depthOpt;

        // Align: resize color to depth resolution (1024x1024) to match intrinsics/point_cloud sample
        if(color.size() != depth.size()) {
            std::cout << "[Info] resizing color " << color.cols << "x" << color.rows
                      << " -> " << depth.cols << "x" << depth.rows << " to align with depth" << std::endl;
            cv::resize(color, color, depth.size(), 0, 0, cv::INTER_LINEAR);
        }

        std::string base = stem(cpath);
        cv::Mat det_vis = color.clone();
        cv::Mat pose_vis = color.clone();
        // save depth->cloud for inspection
        std::filesystem::create_directories("output_ply");
        saveDepthAsPly(depth, kCam, "output_ply/cloud_" + base + ".ply");

        auto det_results = rtmDet.rtmDetection(color, score_thr, nms_thr);
        rtmDet.drawDetResults(det_vis, det_results);

        std::vector<std::vector<cv::Point2f>> allKps2d;
        std::vector<std::vector<cv::Point3f>> allKps3d;
        std::vector<std::vector<uint16_t>>    allDepthRaw;
        std::vector<float>                    dists_mm;
        int person_id = 0;
        for(const auto& bbox : det_results) {
            auto kps = rtmPose.rtmPose(color, bbox, kpt_thr);
            if(kps.size() != rtmPose.getJointNum()) continue;

            std::vector<uint16_t> rawDepth(kps.size(), 0);
            auto kps3d = keypointsTo3D(kps, depth, kCam);
            float dist = distanceMm(kps3d[5], kps3d[6]); // default: shoulders

            allKps2d.push_back(kps);
            allKps3d.push_back(kps3d);
            // fill raw depth for logging
            for(size_t j=0; j<kps.size(); ++j) {
                if(std::isfinite(kps3d[j].z))
                    rawDepth[j] = static_cast<uint16_t>(kps3d[j].z / kCam.depth_scale);
            }
            allDepthRaw.push_back(rawDepth);
            dists_mm.push_back(dist);

            if(dist > 0) {
                std::cout << "[Distance] " << base << " person#" << person_id
                          << " shoulder dist: " << dist << " mm (" << dist/1000.0f << " m)" << std::endl;
            } else {
                std::cout << "[Distance] " << base << " person#" << person_id
                          << " shoulder dist: invalid (depth missing)" << std::endl;
            }

            // print all joints 3D
            for(size_t j=0; j<kps3d.size(); ++j) {
                const auto& p3 = kps3d[j];
                std::cout << "  [P3D] person#" << person_id << " joint#" << j
                          << " : (" << p3.x << ", " << p3.y << ", " << p3.z << ") mm" << std::endl;
            }
            ++person_id;
        }

        if(!allKps2d.empty()) {
            rtmPose.drawPoseResults(pose_vis, allKps2d);
            for(size_t i = 0; i < allKps2d.size(); ++i) {
                annotateDistance(pose_vis, allKps2d[i], 5, 6, dists_mm[i]);
            }
            savePose3D(base, allKps3d, allKps2d, allDepthRaw);
        }

        cv::imwrite(detSavePath + "/det_" + base + ".jpg", det_vis);
        cv::imwrite(poseSavePath + "/pose_" + base + ".jpg", pose_vis);

        std::cout << "Processed " << cpath << " (" << ++idx << "/" << colorPaths.size() << ")\n";
    }

    return 0;
}
