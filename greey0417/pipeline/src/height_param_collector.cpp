#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <libobsensor/ObSensor.hpp>

#include "person_pipeline.h"
#include "ir_to_bgr.h"
#include "camera_param_io.h"
#include "pipeline_visualizer.h"

namespace {

constexpr int kJointCount = 17;
const std::array<const char*, kJointCount> kJointNames = {
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
    "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle"};

// COCO-17 adjacent skeleton edges.
const std::array<std::pair<int, int>, 18> kSkeletonEdges = {{
    {0, 1}, {0, 2}, {1, 3}, {2, 4},
    {3, 5}, {4, 6}, {5, 6},
    {5, 7}, {7, 9},
    {6, 8}, {8, 10},
    {5, 11}, {6, 12}, {11, 12},
    {11, 13}, {13, 15},
    {12, 14}, {14, 16},
}};

enum class PostureType {
    Stand,
    Sit,
};

enum class InputMode {
    Idle,
    StandWindow,
    RecordStand,
    RecordSit,
};

struct CliOptions {
    std::string det_model;
    std::string belt_model;
    std::string pose_model;
    std::string det_labels;
    std::string belt_labels;
    std::string mono_model;
    std::string mono_calib;
    std::string camera_param_file;
    std::string camera_param_profile{"ir"};

    std::string out_dir{"height_collect_out"};
    std::string session_id;
    std::string subject_prefix{"subject"};
    int subject_index_start{1};

    int width{1024};
    int height{1024};
    int fps{5};
    int infer_width{384};
    int infer_height{384};
    int stand_window_frames{30};
    int max_frames{-1};
    float depth_scale_override{-1.f};  // <=0: use sensor-reported value scale
    bool no_display{false};
    bool show_help{false};
};

struct FrameRecord {
    std::string session_id;
    std::string subject_id;
    PostureType posture{PostureType::Stand};

    int frame_idx{0};
    int64_t timestamp_ms{0};
    int track_id{-1};
    cv::Rect bbox;

    float height_ref_mm{-1.f};
    float height_meas_mm{-1.f};
    float height_meas_conf{0.f};
    float height_est_mm{-1.f};
    float height_est_conf{0.f};
    float height_best_mm{-1.f};
    float height_best_conf{0.f};
    std::string height_best_src{"none"};
    float height_bbox_mm{-1.f};
    std::string depth_path;
    std::string kps2d_path;

    std::vector<float> edges_meas_mm;
    std::vector<float> edges_est_mm;
};

struct SubjectState {
    int index{1};
    std::string id;

    bool height_ref_confirmed{false};
    float height_ref_mm{-1.f};

    bool stand_window_ready{false};
    float stand_window_auto_height_mm{-1.f};
    float stand_window_auto_conf{0.f};
    std::vector<float> stand_window_height_best_mm;
    std::vector<float> stand_window_height_conf;

    std::vector<FrameRecord> records;
};

struct LockState {
    bool has_lock{false};
    int track_id{-1};
    cv::Rect bbox;
};

struct SummaryStats {
    int frame_count{0};
    int valid_height_count{0};
    float height_median_mm{-1.f};
    float height_mean_mm{-1.f};
    float height_std_mm{-1.f};
    std::vector<float> edge_meas_median_mm;
    std::vector<float> edge_est_median_mm;
};

bool parseInt(const std::string& s, int& out) {
    try {
        size_t idx = 0;
        int v = std::stoi(s, &idx);
        if (idx != s.size()) return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

bool parseFloat(const std::string& s, float& out) {
    try {
        size_t idx = 0;
        float v = std::stof(s, &idx);
        if (idx != s.size()) return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

bool needValue(int i, int argc, const std::string& arg) {
    if (i + 1 >= argc) {
        std::cerr << "missing value for " << arg << std::endl;
        return false;
    }
    return true;
}

void printUsage(const char* prog) {
    std::cout
        << "Usage:\n"
        << "  " << prog << " <det.onnx> <belt.onnx> <pose.onnx> [options]\n"
        << "\nOptions:\n"
        << "  --det-labels <path>\n"
        << "  --belt-labels <path>\n"
        << "  --mono-model <path>\n"
        << "  --mono-calib <path>\n"
        << "  --camera-param-file <path>    Load camera intrinsics/distortion from cam_param.txt-style file\n"
        << "  --camera-param-profile <rgb|ir> Profile inside --camera-param-file, default ir\n"
        << "  --out-dir <dir>                 Output directory (default: height_collect_out)\n"
        << "  --session-id <id>               Optional custom session id\n"
        << "  --subject-prefix <prefix>       Default: subject\n"
        << "  --subject-index <N>             Default: 1\n"
        << "  --width <W>                     Stream width (default: 1024)\n"
        << "  --height <H>                    Stream height (default: 1024)\n"
        << "  --fps <fps>                     Stream fps (default: 5)\n"
        << "  --infer-width <W>               Inference width after resize (default: 384)\n"
        << "  --infer-height <H>              Inference height after resize (default: 384)\n"
        << "  --depth-scale <s>               Override depth scale (raw*scale => mm)\n"
        << "  --stand-window <N>              Deprecated in manual-height mode\n"
        << "  --max-frames <N>                Stop after N frames (default: no limit)\n"
        << "  --no-display                    Disable imshow window\n"
        << "  -h, --help\n"
        << "\nHotkeys:\n"
        << "  h : manually input current subject height reference\n"
        << "  b : toggle stand sample recording\n"
        << "  c : toggle sit sample recording\n"
        << "  n : finalize current subject and move to next\n"
        << "  r : reset current subject\n"
        << "  q / ESC : quit\n";
}

bool parseCli(int argc, char** argv, CliOptions& opt) {
    if (argc == 2) {
        const std::string arg = argv[1];
        if (arg == "-h" || arg == "--help") {
            opt.show_help = true;
            return true;
        }
    }
    if (argc < 4) {
        printUsage(argv[0]);
        return false;
    }
    opt.det_model = argv[1];
    opt.belt_model = argv[2];
    opt.pose_model = argv[3];

    for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            opt.show_help = true;
            return true;
        } else if (arg == "--det-labels") {
            if (!needValue(i, argc, arg)) return false;
            opt.det_labels = argv[++i];
        } else if (arg == "--belt-labels") {
            if (!needValue(i, argc, arg)) return false;
            opt.belt_labels = argv[++i];
        } else if (arg == "--mono-model") {
            if (!needValue(i, argc, arg)) return false;
            opt.mono_model = argv[++i];
        } else if (arg == "--mono-calib") {
            if (!needValue(i, argc, arg)) return false;
            opt.mono_calib = argv[++i];
        } else if (arg == "--camera-param-file") {
            if (!needValue(i, argc, arg)) return false;
            opt.camera_param_file = argv[++i];
        } else if (arg == "--camera-param-profile") {
            if (!needValue(i, argc, arg)) return false;
            opt.camera_param_profile = argv[++i];
        } else if (arg == "--out-dir") {
            if (!needValue(i, argc, arg)) return false;
            opt.out_dir = argv[++i];
        } else if (arg == "--session-id") {
            if (!needValue(i, argc, arg)) return false;
            opt.session_id = argv[++i];
        } else if (arg == "--subject-prefix") {
            if (!needValue(i, argc, arg)) return false;
            opt.subject_prefix = argv[++i];
        } else if (arg == "--subject-index") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseInt(argv[++i], opt.subject_index_start) || opt.subject_index_start <= 0) {
                std::cerr << "invalid --subject-index value" << std::endl;
                return false;
            }
        } else if (arg == "--width") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseInt(argv[++i], opt.width) || opt.width <= 0) {
                std::cerr << "invalid --width value" << std::endl;
                return false;
            }
        } else if (arg == "--height") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseInt(argv[++i], opt.height) || opt.height <= 0) {
                std::cerr << "invalid --height value" << std::endl;
                return false;
            }
        } else if (arg == "--fps") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseInt(argv[++i], opt.fps) || opt.fps <= 0) {
                std::cerr << "invalid --fps value" << std::endl;
                return false;
            }
        } else if (arg == "--infer-width") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseInt(argv[++i], opt.infer_width) || opt.infer_width <= 0) {
                std::cerr << "invalid --infer-width value" << std::endl;
                return false;
            }
        } else if (arg == "--infer-height") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseInt(argv[++i], opt.infer_height) || opt.infer_height <= 0) {
                std::cerr << "invalid --infer-height value" << std::endl;
                return false;
            }
        } else if (arg == "--stand-window") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseInt(argv[++i], opt.stand_window_frames) || opt.stand_window_frames <= 0) {
                std::cerr << "invalid --stand-window value" << std::endl;
                return false;
            }
        } else if (arg == "--max-frames") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseInt(argv[++i], opt.max_frames) || opt.max_frames <= 0) {
                std::cerr << "invalid --max-frames value" << std::endl;
                return false;
            }
        } else if (arg == "--depth-scale") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseFloat(argv[++i], opt.depth_scale_override) || opt.depth_scale_override <= 0.f) {
                std::cerr << "invalid --depth-scale value" << std::endl;
                return false;
            }
        } else if (arg == "--no-display") {
            opt.no_display = true;
        } else {
            std::cerr << "unknown option: " << arg << std::endl;
            return false;
        }
    }
    return true;
}

std::string currentSessionId() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    localtime_r(&tt, &tm);
    std::ostringstream oss;
    oss << std::put_time(&tm, "%Y%m%d_%H%M%S");
    return oss.str();
}

bool isValidMm(float v) {
    return std::isfinite(v) && v > 1e-3f;
}

float iouRect(const cv::Rect& a, const cv::Rect& b) {
    const int x1 = std::max(a.x, b.x);
    const int y1 = std::max(a.y, b.y);
    const int x2 = std::min(a.x + a.width, b.x + b.width);
    const int y2 = std::min(a.y + a.height, b.y + b.height);
    if (x2 <= x1 || y2 <= y1) return 0.f;
    const float inter = static_cast<float>((x2 - x1) * (y2 - y1));
    const float uni = static_cast<float>(a.area() + b.area()) - inter;
    if (uni <= 1e-6f) return 0.f;
    return inter / uni;
}

bool selectPreferredHeight(const PersonResult& r,
                           float& out_height_mm,
                           float& out_conf,
                           std::string& out_src) {
    out_height_mm = -1.f;
    out_conf = 0.f;
    out_src = "none";
    if (isValidMm(r.height_mm_est)) {
        out_height_mm = r.height_mm_est;
        out_conf = std::clamp(r.height_conf_est, 0.f, 1.f);
        out_src = "est";
        return true;
    }
    if (isValidMm(r.height_mm)) {
        out_height_mm = r.height_mm;
        out_conf = std::clamp(r.height_conf, 0.f, 1.f);
        out_src = "meas";
        return true;
    }
    return false;
}

bool isValidPoint3d(const cv::Point3f& p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) && p.z > 1e-3f;
}

bool getJointDistanceMm(const std::vector<cv::Point3f>& kps3d,
                        int a, int b,
                        float& out_dist_mm) {
    out_dist_mm = -1.f;
    if (a < 0 || b < 0) return false;
    if (a >= static_cast<int>(kps3d.size()) || b >= static_cast<int>(kps3d.size())) return false;
    if (!isValidPoint3d(kps3d[a]) || !isValidPoint3d(kps3d[b])) return false;
    const float d = distanceMm(kps3d[a], kps3d[b]);
    if (!isValidMm(d)) return false;
    out_dist_mm = d;
    return true;
}

float meanAvailableMm(float a, float b) {
    const bool va = isValidMm(a);
    const bool vb = isValidMm(b);
    if (va && vb) return 0.5f * (a + b);
    if (va) return a;
    if (vb) return b;
    return -1.f;
}

bool currentModeIsSit(InputMode mode, float& out_is_sit) {
    switch (mode) {
        case InputMode::RecordSit:
            out_is_sit = 1.f;
            return true;
        case InputMode::StandWindow:
        case InputMode::RecordStand:
            out_is_sit = 0.f;
            return true;
        case InputMode::Idle:
            break;
    }
    out_is_sit = -1.f;
    return false;
}

bool computeCurrentBestHeightFormula(const PersonResult& r,
                                     InputMode mode,
                                     float& out_height_mm,
                                     float& out_conf,
                                     std::string& out_src) {
    out_height_mm = -1.f;
    out_conf = 0.f;
    out_src = "none";

    float is_sit = -1.f;
    if (!currentModeIsSit(mode, is_sit)) return false;

    float ear_sh_l = -1.f;
    float ear_sh_r = -1.f;
    float shoulder_width = -1.f;
    float upper_arm_l = -1.f;
    float upper_arm_r = -1.f;
    float lower_arm_l = -1.f;
    float lower_arm_r = -1.f;
    float torso_l = -1.f;
    float torso_r = -1.f;
    float hip_width = -1.f;

    (void)getJointDistanceMm(r.kps3d, 3, 5, ear_sh_l);
    (void)getJointDistanceMm(r.kps3d, 4, 6, ear_sh_r);
    (void)getJointDistanceMm(r.kps3d, 5, 6, shoulder_width);
    (void)getJointDistanceMm(r.kps3d, 5, 7, upper_arm_l);
    (void)getJointDistanceMm(r.kps3d, 6, 8, upper_arm_r);
    (void)getJointDistanceMm(r.kps3d, 7, 9, lower_arm_l);
    (void)getJointDistanceMm(r.kps3d, 8, 10, lower_arm_r);
    (void)getJointDistanceMm(r.kps3d, 5, 11, torso_l);
    (void)getJointDistanceMm(r.kps3d, 6, 12, torso_r);
    (void)getJointDistanceMm(r.kps3d, 11, 12, hip_width);

    const float ear_to_shoulder_mean_mm = meanAvailableMm(ear_sh_l, ear_sh_r);
    const float upper_arm_mean_mm = meanAvailableMm(upper_arm_l, upper_arm_r);
    const float lower_arm_mean_mm = meanAvailableMm(lower_arm_l, lower_arm_r);
    const float torso_mean_mm = meanAvailableMm(torso_l, torso_r);

    if (!isValidMm(ear_to_shoulder_mean_mm) ||
        !isValidMm(shoulder_width) ||
        !isValidMm(upper_arm_mean_mm) ||
        !isValidMm(lower_arm_mean_mm) ||
        !isValidMm(torso_mean_mm) ||
        !isValidMm(hip_width)) {
        return false;
    }

    const float height_mm =
        1704.181638f +
        0.006614f * ear_to_shoulder_mean_mm -
        0.087055f * shoulder_width +
        0.146148f * upper_arm_mean_mm +
        0.020795f * lower_arm_mean_mm +
        0.131628f * torso_mean_mm -
        0.031613f * hip_width +
        22.855714f * is_sit;
    if (!isValidMm(height_mm)) return false;

    out_height_mm = height_mm;
    out_conf = 1.f;
    out_src = (is_sit > 0.5f) ? "formula_sit" : "formula_stand";
    return true;
}

uint16_t sampleDepthMedianNonZero(const cv::Mat& depth_u16, int x, int y, int radius) {
    if (depth_u16.empty() || depth_u16.type() != CV_16UC1) return 0;
    if (x < 0 || y < 0 || x >= depth_u16.cols || y >= depth_u16.rows) return 0;
    const int r = std::max(0, radius);
    std::vector<uint16_t> vals;
    vals.reserve((2 * r + 1) * (2 * r + 1));
    for (int dy = -r; dy <= r; ++dy) {
        const int yy = y + dy;
        if (yy < 0 || yy >= depth_u16.rows) continue;
        const uint16_t* row = depth_u16.ptr<uint16_t>(yy);
        for (int dx = -r; dx <= r; ++dx) {
            const int xx = x + dx;
            if (xx < 0 || xx >= depth_u16.cols) continue;
            const uint16_t d = row[xx];
            if (d != 0) vals.push_back(d);
        }
    }
    if (vals.empty()) return 0;
    const size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
    return vals[mid];
}

bool backProjectPixelWithMedianDepth(const cv::Point2f& p,
                                     const cv::Mat& depth_u16,
                                     const CameraParam& cam,
                                     int median_radius,
                                     cv::Point3f& out_p3d) {
    if (depth_u16.empty() || depth_u16.type() != CV_16UC1) return false;
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) return false;
    if (!std::isfinite(cam.fx) || !std::isfinite(cam.fy) || cam.fx == 0.0 || cam.fy == 0.0) return false;

    const int x = static_cast<int>(std::round(p.x));
    const int y = static_cast<int>(std::round(p.y));
    const uint16_t d_raw = sampleDepthMedianNonZero(depth_u16, x, y, median_radius);
    if (d_raw == 0) return false;

    const cv::Point2f pn = undistortPixelToNormalized(p, cam);
    if (!std::isfinite(pn.x) || !std::isfinite(pn.y)) return false;

    const double z = static_cast<double>(d_raw) * cam.depth_scale;  // mm
    out_p3d = cv::Point3f(static_cast<float>(pn.x * z),
                          static_cast<float>(pn.y * z),
                          static_cast<float>(z));
    return std::isfinite(out_p3d.x) && std::isfinite(out_p3d.y) && std::isfinite(out_p3d.z) &&
           out_p3d.z > 1e-3f;
}

float computeBboxCenterlineHeightMm(const cv::Rect& bbox,
                                    const std::vector<cv::Point2f>& kps2d,
                                    const cv::Mat& depth_u16,
                                    const CameraParam& cam) {
    if (depth_u16.empty() || depth_u16.type() != CV_16UC1) return -1.f;
    if (bbox.width < 4 || bbox.height < 8) return -1.f;
    if (kps2d.size() <= 16) return -1.f;
    cv::Rect img_rect(0, 0, depth_u16.cols, depth_u16.rows);
    cv::Rect r = bbox & img_rect;
    if (r.width < 4 || r.height < 8) return -1.f;

    const cv::Point2f& l_ank = kps2d[15];
    const cv::Point2f& r_ank = kps2d[16];
    if (!std::isfinite(l_ank.x) || !std::isfinite(l_ank.y) ||
        !std::isfinite(r_ank.x) || !std::isfinite(r_ank.y)) {
        return -1.f;
    }
    float cx = 0.5f * (l_ank.x + r_ank.x);
    cx = std::clamp(cx, static_cast<float>(r.x), static_cast<float>(r.x + r.width - 1));
    // Avoid top/bottom border artifacts: use 8% and 92% along bbox height.
    const float y_top = static_cast<float>(r.y + 0.03f * r.height);
    const float y_bot = static_cast<float>(r.y + 0.97f * r.height);
    cv::Point3f p3d_top;
    cv::Point3f p3d_bot;
    constexpr int kMedianRadius = 3;  // 7x7 neighborhood
    if (!backProjectPixelWithMedianDepth(cv::Point2f(cx, y_top), depth_u16, cam, kMedianRadius, p3d_top)) {
        return -1.f;
    }
    if (!backProjectPixelWithMedianDepth(cv::Point2f(cx, y_bot), depth_u16, cam, kMedianRadius, p3d_bot)) {
        return -1.f;
    }
    const float d = distanceMm(p3d_top, p3d_bot);
    return isValidMm(d) ? d : -1.f;
}

float medianOfValid(std::vector<float> vals) {
    vals.erase(std::remove_if(vals.begin(), vals.end(), [](float v) {
        return !isValidMm(v);
    }), vals.end());
    if (vals.empty()) return -1.f;
    const size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
    float med = vals[mid];
    if (vals.size() % 2 == 0) {
        std::nth_element(vals.begin(), vals.begin() + mid - 1, vals.end());
        med = 0.5f * (med + vals[mid - 1]);
    }
    return med;
}

float meanOfValid(const std::vector<float>& vals) {
    double sum = 0.0;
    int n = 0;
    for (float v : vals) {
        if (!isValidMm(v)) continue;
        sum += v;
        ++n;
    }
    if (n <= 0) return -1.f;
    return static_cast<float>(sum / static_cast<double>(n));
}

float stdOfValid(const std::vector<float>& vals, float mean) {
    if (!isValidMm(mean)) return -1.f;
    double acc = 0.0;
    int n = 0;
    for (float v : vals) {
        if (!isValidMm(v)) continue;
        const double d = static_cast<double>(v) - static_cast<double>(mean);
        acc += d * d;
        ++n;
    }
    if (n <= 1) return 0.f;
    return static_cast<float>(std::sqrt(acc / static_cast<double>(n - 1)));
}

std::string fmtFloatCsv(float v) {
    if (!std::isfinite(v) || v <= 0.f) return "";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << v;
    return oss.str();
}

std::string postureName(PostureType p) {
    return (p == PostureType::Stand) ? "stand" : "sit";
}

bool parseManualHeightMm(const std::string& line, float& out_mm) {
    std::stringstream ss(line);
    float value = 0.f;
    std::string extra;
    if (!(ss >> value) || (ss >> extra) || !std::isfinite(value)) {
        return false;
    }

    if (value <= 0.f) return false;
    if (value <= 300.f) {
        value *= 10.f;  // treat 170~180 style input as cm
    }
    if (value < 500.f || value > 2500.f) {
        return false;
    }
    out_mm = value;
    return true;
}

bool promptManualHeightReference(SubjectState& subject) {
    while (true) {
        std::cout << "\n[collector] input height for " << subject.id
                  << " (cm or mm, e.g. 172 or 1720, empty=cancel): "
                  << std::flush;

        std::string line;
        if (!std::getline(std::cin, line)) {
            std::cin.clear();
            std::cout << "\n[collector] manual height input aborted" << std::endl;
            return false;
        }
        if (line.empty()) {
            std::cout << "[collector] manual height input cancelled" << std::endl;
            return false;
        }

        float height_mm = -1.f;
        if (!parseManualHeightMm(line, height_mm)) {
            std::cout << "[collector] invalid input, use 172 or 1720" << std::endl;
            continue;
        }

        subject.height_ref_mm = height_mm;
        subject.height_ref_confirmed = true;
        std::cout << "[collector] manual height reference confirmed: "
                  << cv::format("%.1f mm", subject.height_ref_mm) << std::endl;
        return true;
    }
}

std::string edgeStem(int a, int b) {
    std::ostringstream oss;
    oss << "edge_" << a << "_" << b;
    return oss.str();
}

std::string frameArtifactStem(const FrameRecord& r) {
    std::ostringstream oss;
    oss << r.subject_id
        << "_" << postureName(r.posture)
        << "_f" << std::setw(6) << std::setfill('0') << r.frame_idx
        << "_t" << r.timestamp_ms;
    return oss.str();
}

bool writeKeypoints2dCsv(const std::filesystem::path& path,
                         const std::vector<cv::Point2f>& kps2d) {
    std::ofstream ofs(path);
    if (!ofs.is_open()) return false;
    ofs << "joint_idx,joint_name,x,y,valid\n";
    for (size_t i = 0; i < kps2d.size(); ++i) {
        const auto& p = kps2d[i];
        const bool valid = std::isfinite(p.x) && std::isfinite(p.y);
        ofs << i << ","
            << ((i < kJointNames.size()) ? kJointNames[i] : "unknown") << ",";
        if (valid) {
            ofs << std::fixed << std::setprecision(3) << p.x << "," << p.y;
        } else {
            ofs << ",";
        }
        ofs << "," << (valid ? 1 : 0) << "\n";
    }
    return true;
}

std::vector<float> computeEdgeDistancesMm(const std::vector<cv::Point3f>& kps3d) {
    std::vector<float> out(kSkeletonEdges.size(), -1.f);
    if (kps3d.empty()) return out;
    for (size_t i = 0; i < kSkeletonEdges.size(); ++i) {
        const int a = kSkeletonEdges[i].first;
        const int b = kSkeletonEdges[i].second;
        if (a < 0 || b < 0 || a >= static_cast<int>(kps3d.size()) || b >= static_cast<int>(kps3d.size())) {
            continue;
        }
        const float d = distanceMm(kps3d[a], kps3d[b]);
        if (isValidMm(d)) out[i] = d;
    }
    return out;
}

int selectTargetIndex(const std::vector<PersonResult>& results, const LockState& lock) {
    if (results.empty()) return -1;
    if (lock.has_lock && lock.track_id >= 0) {
        for (size_t i = 0; i < results.size(); ++i) {
            if (results[i].behavior_track_id == lock.track_id) return static_cast<int>(i);
        }
    }
    if (lock.has_lock) {
        float best_iou = 0.15f;
        int best_idx = -1;
        for (size_t i = 0; i < results.size(); ++i) {
            const float iou = iouRect(lock.bbox, results[i].det.bbox);
            if (iou > best_iou) {
                best_iou = iou;
                best_idx = static_cast<int>(i);
            }
        }
        if (best_idx >= 0) return best_idx;
    }
    int best_idx = 0;
    int best_area = results[0].det.bbox.area();
    for (size_t i = 1; i < results.size(); ++i) {
        const int area = results[i].det.bbox.area();
        if (area > best_area) {
            best_area = area;
            best_idx = static_cast<int>(i);
        }
    }
    return best_idx;
}

cv::Mat depthFrameToMatU16(const std::shared_ptr<ob::Frame>& depth_frame_raw,
                           float* out_scale_mm_per_raw,
                           int64_t* out_index) {
    auto depth = depth_frame_raw ? depth_frame_raw->as<ob::DepthFrame>() : nullptr;
    if (!depth) return cv::Mat();
    const auto fmt = depth->getFormat();
    if (fmt != OB_FORMAT_Y16) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::cerr << "[collector] unsupported depth format=" << fmt << " (expect OB_FORMAT_Y16)" << std::endl;
        }
        return cv::Mat();
    }
    const int w = static_cast<int>(depth->getWidth());
    const int h = static_cast<int>(depth->getHeight());
    if (w <= 0 || h <= 0) return cv::Mat();
    const auto* data = reinterpret_cast<const uint16_t*>(depth->getData());
    if (!data) return cv::Mat();

    if (out_scale_mm_per_raw) {
        *out_scale_mm_per_raw = depth->getValueScale();
    }
    if (out_index) {
        *out_index = static_cast<int64_t>(depth->getIndex());
    }

    cv::Mat view(h, w, CV_16UC1, const_cast<uint16_t*>(data));
    return view.clone();
}

cv::Mat irFrameToRawMat(const std::shared_ptr<ob::Frame>& ir_frame_raw, int64_t* out_index) {
    auto ir = ir_frame_raw ? ir_frame_raw->as<ob::VideoFrame>() : nullptr;
    if (!ir) return cv::Mat();
    const int w = static_cast<int>(ir->getWidth());
    const int h = static_cast<int>(ir->getHeight());
    if (w <= 0 || h <= 0) return cv::Mat();
    const auto fmt = ir->getFormat();
    const auto* data = static_cast<const uint8_t*>(ir->getData());
    if (!data) return cv::Mat();
    if (out_index) {
        *out_index = static_cast<int64_t>(ir->getIndex());
    }

    if (fmt == OB_FORMAT_Y8) {
        cv::Mat view(h, w, CV_8UC1, const_cast<uint8_t*>(data));
        return view.clone();
    }
    if (fmt == OB_FORMAT_Y16) {
        cv::Mat view(h, w, CV_16UC1, const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(data)));
        return view.clone();
    }
    if (fmt == OB_FORMAT_BGR) {
        cv::Mat view(h, w, CV_8UC3, const_cast<uint8_t*>(data));
        cv::Mat gray;
        cv::cvtColor(view, gray, cv::COLOR_BGR2GRAY);
        return gray;
    }
    if (fmt == OB_FORMAT_RGB) {
        cv::Mat view(h, w, CV_8UC3, const_cast<uint8_t*>(data));
        cv::Mat bgr;
        cv::cvtColor(view, bgr, cv::COLOR_RGB2BGR);
        cv::Mat gray;
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
        return gray;
    }
    if (fmt == OB_FORMAT_BGRA) {
        cv::Mat view(h, w, CV_8UC4, const_cast<uint8_t*>(data));
        cv::Mat bgr;
        cv::cvtColor(view, bgr, cv::COLOR_BGRA2BGR);
        cv::Mat gray;
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
        return gray;
    }
    static bool warned = false;
    if (!warned) {
        warned = true;
        std::cerr << "[collector] unsupported IR format=" << fmt << std::endl;
    }
    return cv::Mat();
}

constexpr float kVisDepthMinMm = 300.f;
constexpr float kVisDepthMaxMm = 5000.f;
constexpr float kPointCloudCenterZMm = 2000.f;
constexpr float kPointCloudMmPerPixel = 8.f;

cv::Vec3b pseudoColor(float t) {
    t = std::clamp(t, 0.f, 1.f);
    const auto ramp = [&](float center) -> uint8_t {
        const float v = std::clamp(1.5f - std::abs(4.f * t - center), 0.f, 1.f);
        return static_cast<uint8_t>(std::round(v * 255.f));
    };
    return cv::Vec3b(ramp(1.f), ramp(2.f), ramp(3.f));
}

cv::Mat makeRawDepthVis(const cv::Mat& depth_u16, float depth_scale_mm) {
    cv::Mat canvas;
    if (depth_u16.empty() || depth_u16.type() != CV_16UC1) {
        canvas = cv::Mat(360, 640, CV_8UC3, cv::Scalar(20, 20, 20));
        cv::putText(canvas, "depth input unavailable", cv::Point(24, 48),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(220, 220, 220), 2, cv::LINE_AA);
        return canvas;
    }

    const float lo_mm = kVisDepthMinMm;
    const float hi_mm = kVisDepthMaxMm;
    const float denom = std::max(1.f, hi_mm - lo_mm);
    cv::Mat depth_mm;
    depth_u16.convertTo(depth_mm, CV_32F, depth_scale_mm);
    cv::Mat depth_norm = (depth_mm - lo_mm) / denom;
    cv::min(depth_norm, 1.0, depth_norm);
    cv::max(depth_norm, 0.0, depth_norm);

    cv::Mat depth_u8;
    depth_norm.convertTo(depth_u8, CV_8U, 255.0);
    cv::Mat mask = (depth_u16 > 0);
    depth_u8.setTo(0, ~mask);

    cv::Mat depth_color;
    cv::applyColorMap(depth_u8, depth_color, cv::COLORMAP_TURBO);
    depth_color.setTo(cv::Scalar(0, 0, 0), ~mask);

    cv::putText(depth_color,
                cv::format("depth input %dx%d fixed range %.0f-%.0f mm", depth_u16.cols, depth_u16.rows, lo_mm, hi_mm),
                cv::Point(14, 28), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
    cv::putText(depth_color,
                cv::format("depth scale=%.4f mm/raw", depth_scale_mm),
                cv::Point(14, 56), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                cv::Scalar(220, 220, 220), 2, cv::LINE_AA);
    return depth_color;
}

struct CloudProjectPoint {
    float vx{0.f};
    float vy{0.f};
    float z_mm{0.f};
};

CloudProjectPoint projectCloudPointForView(const cv::Point3f& p) {
    constexpr float kYawDeg = 35.f;
    constexpr float kPitchDeg = 18.f;
    const float yaw = kYawDeg * static_cast<float>(CV_PI) / 180.f;
    const float pitch = kPitchDeg * static_cast<float>(CV_PI) / 180.f;
    const float cy = std::cos(yaw);
    const float sy = std::sin(yaw);
    const float cp = std::cos(pitch);
    const float sp = std::sin(pitch);

    const float y_up = -p.y;
    const float xr = cy * p.x + sy * p.z;
    const float zr = -sy * p.x + cy * p.z;
    const float yr = cp * y_up - sp * zr;
    return {xr, yr, p.z};
}

bool sameCameraCalibration(const CameraParam& a, const CameraParam& b) {
    constexpr double kEps = 1e-9;
    return a.alignedSize == b.alignedSize &&
           a.fisheye == b.fisheye &&
           std::abs(a.fx - b.fx) < kEps &&
           std::abs(a.fy - b.fy) < kEps &&
           std::abs(a.skew - b.skew) < kEps &&
           std::abs(a.cx - b.cx) < kEps &&
           std::abs(a.cy - b.cy) < kEps &&
           std::abs(a.k1 - b.k1) < kEps &&
           std::abs(a.k2 - b.k2) < kEps &&
           std::abs(a.k3 - b.k3) < kEps &&
           std::abs(a.k4 - b.k4) < kEps &&
           std::abs(a.k5 - b.k5) < kEps &&
           std::abs(a.k6 - b.k6) < kEps &&
           std::abs(a.p1 - b.p1) < kEps &&
           std::abs(a.p2 - b.p2) < kEps;
}

struct PointCloudUndistortCache {
    cv::Size size;
    int step{0};
    CameraParam cam{};
    std::vector<cv::Point2f> distorted_pixels;
    std::vector<cv::Point2f> undistorted_pixels;
};

const PointCloudUndistortCache& getPointCloudUndistortCache(const cv::Size& size,
                                                            const CameraParam& cam,
                                                            int step) {
    static thread_local PointCloudUndistortCache cache;
    if (cache.size == size &&
        cache.step == step &&
        sameCameraCalibration(cache.cam, cam) &&
        !cache.distorted_pixels.empty() &&
        cache.distorted_pixels.size() == cache.undistorted_pixels.size()) {
        return cache;
    }

    cache = PointCloudUndistortCache{};
    cache.size = size;
    cache.step = step;
    cache.cam = cam;

    cache.distorted_pixels.reserve((size.height / step + 1) * (size.width / step + 1));
    for (int y = 0; y < size.height; y += step) {
        for (int x = 0; x < size.width; x += step) {
            cache.distorted_pixels.emplace_back(static_cast<float>(x), static_cast<float>(y));
        }
    }

    cache.undistorted_pixels = undistortPixelsToNormalized(cache.distorted_pixels, cam);
    return cache;
}

cv::Mat makePointCloudVis(const cv::Mat& depth_u16,
                          const CameraParam& cam,
                          const std::vector<cv::Point3f>* kps3d,
                          const std::vector<cv::Point3f>* kps3d_est) {
    constexpr int kCanvasW = 960;
    constexpr int kCanvasH = 720;
    constexpr int kMargin = 36;
    cv::Mat canvas(kCanvasH, kCanvasW, CV_8UC3, cv::Scalar(12, 12, 12));

    if (depth_u16.empty() || depth_u16.type() != CV_16UC1 ||
        !std::isfinite(cam.fx) || !std::isfinite(cam.fy) || cam.fx == 0.0 || cam.fy == 0.0) {
        cv::putText(canvas, "point cloud unavailable", cv::Point(24, 48),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(220, 220, 220), 2, cv::LINE_AA);
        return canvas;
    }

    struct Sample {
        CloudProjectPoint proj;
        cv::Vec3b color;
    };

    const int step = std::max(2, std::max(depth_u16.cols, depth_u16.rows) / 180);
    std::vector<Sample> pts;
    pts.reserve((depth_u16.rows / step + 1) * (depth_u16.cols / step + 1));
    const CloudProjectPoint view_center = projectCloudPointForView(cv::Point3f(0.f, 0.f, kPointCloudCenterZMm));
    const float view_scale = 1.f / kPointCloudMmPerPixel;
    const PointCloudUndistortCache& undistort_cache =
        getPointCloudUndistortCache(depth_u16.size(), cam, step);

    for (size_t i = 0; i < undistort_cache.distorted_pixels.size(); ++i) {
        const cv::Point2f& pd = undistort_cache.distorted_pixels[i];
        const cv::Point2f& pn = undistort_cache.undistorted_pixels[i];
        if (!std::isfinite(pn.x) || !std::isfinite(pn.y)) continue;

        const int dx = static_cast<int>(pd.x);
        const int dy = static_cast<int>(pd.y);
        if (dx < 0 || dy < 0 || dx >= depth_u16.cols || dy >= depth_u16.rows) continue;

        const uint16_t d_raw = depth_u16.at<uint16_t>(dy, dx);
        if (d_raw == 0) continue;

        const float z = static_cast<float>(d_raw) * static_cast<float>(cam.depth_scale);
        if (!std::isfinite(z) || z < kVisDepthMinMm || z > kVisDepthMaxMm) continue;

        const float px = pn.x * z;
        const float py = pn.y * z;
        CloudProjectPoint proj = projectCloudPointForView(cv::Point3f(px, py, z));
        pts.push_back({proj, cv::Vec3b()});
    }

    if (pts.empty()) {
        cv::putText(canvas, "point cloud empty", cv::Point(24, 48),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(220, 220, 220), 2, cv::LINE_AA);
        return canvas;
    }

    for (auto& p : pts) {
        const float t = (p.proj.z_mm - kVisDepthMinMm) / std::max(1.f, kVisDepthMaxMm - kVisDepthMinMm);
        p.color = pseudoColor(1.f - t);
    }
    std::sort(pts.begin(), pts.end(), [](const Sample& a, const Sample& b) {
        return a.proj.z_mm > b.proj.z_mm;
    });

    for (const auto& p : pts) {
        const int u = kCanvasW / 2 + static_cast<int>(std::round((p.proj.vx - view_center.vx) * view_scale));
        const int v = kCanvasH / 2 - static_cast<int>(std::round((p.proj.vy - view_center.vy) * view_scale));
        if (u < 0 || u >= canvas.cols || v < 0 || v >= canvas.rows) continue;
        canvas.at<cv::Vec3b>(v, u) = p.color;
    }

    auto to_canvas = [&](const cv::Point3f& p, cv::Point& out) -> bool {
        if (!isValidPoint3d(p)) return false;
        const CloudProjectPoint proj = projectCloudPointForView(p);
        const int u = kCanvasW / 2 + static_cast<int>(std::round((proj.vx - view_center.vx) * view_scale));
        const int v = kCanvasH / 2 - static_cast<int>(std::round((proj.vy - view_center.vy) * view_scale));
        if (u < 0 || u >= canvas.cols || v < 0 || v >= canvas.rows) return false;
        out = cv::Point(u, v);
        return true;
    };

    auto draw_skeleton = [&](const std::vector<cv::Point3f>* pts3d,
                             const cv::Scalar& color,
                             const char* label) {
        if (!pts3d || pts3d->empty()) return;
        for (const auto& edge : kSkeletonEdges) {
            if (edge.first >= static_cast<int>(pts3d->size()) || edge.second >= static_cast<int>(pts3d->size())) {
                continue;
            }
            cv::Point a;
            cv::Point b;
            if (!to_canvas((*pts3d)[edge.first], a) || !to_canvas((*pts3d)[edge.second], b)) continue;
            cv::line(canvas, a, b, color, 2, cv::LINE_AA);
        }
        int valid_count = 0;
        cv::Point anchor;
        for (size_t i = 0; i < pts3d->size(); ++i) {
            cv::Point p;
            if (!to_canvas((*pts3d)[i], p)) continue;
            cv::circle(canvas, p, 4, color, -1, cv::LINE_AA);
            if (valid_count == 0) anchor = p;
            ++valid_count;
        }
        if (valid_count > 0) {
            cv::putText(canvas, cv::format("%s joints=%d", label, valid_count),
                        anchor + cv::Point(8, -8), cv::FONT_HERSHEY_SIMPLEX, 0.55,
                        color, 2, cv::LINE_AA);
        }
    };

    draw_skeleton(kps3d, cv::Scalar(80, 255, 80), "meas");
    draw_skeleton(kps3d_est, cv::Scalar(0, 180, 255), "est");

    cv::rectangle(canvas, cv::Rect(kMargin - 1, kMargin - 1,
                                   kCanvasW - 2 * (kMargin - 1),
                                   kCanvasH - 2 * (kMargin - 1)),
                  cv::Scalar(60, 60, 60), 1, cv::LINE_AA);
    cv::putText(canvas,
                cv::format("point cloud depth=%dx%d step=%d fixed z=%.0f-%.0f mm", depth_u16.cols, depth_u16.rows,
                           step, kVisDepthMinMm, kVisDepthMaxMm),
                cv::Point(14, 28), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
    cv::putText(canvas,
                cv::format("scale=1px/%.1fmm center_z=%.0fmm undistort=on", kPointCloudMmPerPixel, kPointCloudCenterZMm),
                cv::Point(14, 56), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                cv::Scalar(220, 220, 220), 2, cv::LINE_AA);
    return canvas;
}

bool getIrDepthMats(const std::shared_ptr<ob::FrameSet>& frameset,
                    cv::Mat& ir_raw,
                    cv::Mat& depth_u16,
                    float& depth_scale,
                    int64_t& ir_idx,
                    int64_t& depth_idx) {
    if (!frameset) return false;
    auto depth_frame_raw = frameset->getFrame(OB_FRAME_DEPTH);
    auto ir_frame_raw = frameset->getFrame(OB_FRAME_IR);
    if (!ir_frame_raw) ir_frame_raw = frameset->getFrame(OB_FRAME_IR_LEFT);
    if (!ir_frame_raw) ir_frame_raw = frameset->getFrame(OB_FRAME_IR_RIGHT);
    if (!depth_frame_raw || !ir_frame_raw) return false;

    depth_u16 = depthFrameToMatU16(depth_frame_raw, &depth_scale, &depth_idx);
    ir_raw = irFrameToRawMat(ir_frame_raw, &ir_idx);
    return !depth_u16.empty() && !ir_raw.empty();
}

void writeFrameHeader(std::ofstream& ofs) {
    ofs
        << "session_id,subject_id,posture,frame_idx,timestamp_ms,track_id,"
        << "bbox_x,bbox_y,bbox_w,bbox_h,"
        << "height_ref_mm,height_meas_mm,height_meas_conf,height_est_mm,height_est_conf,"
        << "height_best_mm,height_best_conf,height_best_src,height_bbox_mm,"
        << "depth_path,kps2d_path";
    for (const auto& e : kSkeletonEdges) {
        ofs << "," << edgeStem(e.first, e.second) << "_meas_mm";
    }
    for (const auto& e : kSkeletonEdges) {
        ofs << "," << edgeStem(e.first, e.second) << "_est_mm";
    }
    ofs << "\n";
}

void writeFrameRecord(std::ofstream& ofs, const FrameRecord& r) {
    ofs
        << r.session_id << ","
        << r.subject_id << ","
        << postureName(r.posture) << ","
        << r.frame_idx << ","
        << r.timestamp_ms << ","
        << r.track_id << ","
        << r.bbox.x << "," << r.bbox.y << "," << r.bbox.width << "," << r.bbox.height << ","
        << fmtFloatCsv(r.height_ref_mm) << ","
        << fmtFloatCsv(r.height_meas_mm) << ","
        << fmtFloatCsv(r.height_meas_conf) << ","
        << fmtFloatCsv(r.height_est_mm) << ","
        << fmtFloatCsv(r.height_est_conf) << ","
        << fmtFloatCsv(r.height_best_mm) << ","
        << fmtFloatCsv(r.height_best_conf) << ","
        << r.height_best_src << ","
        << fmtFloatCsv(r.height_bbox_mm) << ","
        << r.depth_path << ","
        << r.kps2d_path;
    for (float v : r.edges_meas_mm) {
        ofs << "," << fmtFloatCsv(v);
    }
    for (float v : r.edges_est_mm) {
        ofs << "," << fmtFloatCsv(v);
    }
    ofs << "\n";
}

void writeSummaryHeader(std::ofstream& ofs) {
    ofs
        << "session_id,subject_id,posture,height_ref_mm,frame_count,valid_height_count,"
        << "height_median_mm,height_mean_mm,height_std_mm";
    for (const auto& e : kSkeletonEdges) {
        ofs << "," << edgeStem(e.first, e.second) << "_meas_median_mm";
    }
    for (const auto& e : kSkeletonEdges) {
        ofs << "," << edgeStem(e.first, e.second) << "_est_median_mm";
    }
    ofs << "\n";
}

SummaryStats summarizeSubjectPosture(const std::vector<FrameRecord>& records, PostureType posture) {
    SummaryStats out;
    std::vector<float> heights;
    std::vector<std::vector<float>> edge_meas_vals(kSkeletonEdges.size());
    std::vector<std::vector<float>> edge_est_vals(kSkeletonEdges.size());

    for (const auto& r : records) {
        if (r.posture != posture) continue;
        ++out.frame_count;
        if (isValidMm(r.height_best_mm)) {
            heights.push_back(r.height_best_mm);
            ++out.valid_height_count;
        }
        for (size_t i = 0; i < kSkeletonEdges.size() && i < r.edges_meas_mm.size(); ++i) {
            if (isValidMm(r.edges_meas_mm[i])) edge_meas_vals[i].push_back(r.edges_meas_mm[i]);
        }
        for (size_t i = 0; i < kSkeletonEdges.size() && i < r.edges_est_mm.size(); ++i) {
            if (isValidMm(r.edges_est_mm[i])) edge_est_vals[i].push_back(r.edges_est_mm[i]);
        }
    }

    out.height_median_mm = medianOfValid(heights);
    out.height_mean_mm = meanOfValid(heights);
    out.height_std_mm = stdOfValid(heights, out.height_mean_mm);
    out.edge_meas_median_mm.resize(kSkeletonEdges.size(), -1.f);
    out.edge_est_median_mm.resize(kSkeletonEdges.size(), -1.f);
    for (size_t i = 0; i < kSkeletonEdges.size(); ++i) {
        out.edge_meas_median_mm[i] = medianOfValid(edge_meas_vals[i]);
        out.edge_est_median_mm[i] = medianOfValid(edge_est_vals[i]);
    }
    return out;
}

void writeSummaryRow(std::ofstream& ofs,
                     const std::string& session_id,
                     const std::string& subject_id,
                     PostureType posture,
                     float height_ref_mm,
                     const SummaryStats& s) {
    ofs
        << session_id << ","
        << subject_id << ","
        << postureName(posture) << ","
        << fmtFloatCsv(height_ref_mm) << ","
        << s.frame_count << ","
        << s.valid_height_count << ","
        << fmtFloatCsv(s.height_median_mm) << ","
        << fmtFloatCsv(s.height_mean_mm) << ","
        << fmtFloatCsv(s.height_std_mm);
    for (float v : s.edge_meas_median_mm) {
        ofs << "," << fmtFloatCsv(v);
    }
    for (float v : s.edge_est_median_mm) {
        ofs << "," << fmtFloatCsv(v);
    }
    ofs << "\n";
}

void resetSubjectState(SubjectState& s, int index, const std::string& prefix) {
    s = SubjectState{};
    s.index = index;
    std::ostringstream oss;
    oss << prefix << "_" << std::setw(3) << std::setfill('0') << index;
    s.id = oss.str();
}

void drawStatusOverlay(cv::Mat& img,
                       const SubjectState& subject,
                       InputMode mode,
                       int target_idx,
                       float latest_best_height,
                       float shoulder_meas,
                       float shoulder_est,
                       float na_l_meas,
                       float na_r_meas,
                       float na_l_est,
                       float na_r_est) {
    const int x = 10;
    int y = 22;
    const int step = 20;
    auto put = [&](const std::string& text, const cv::Scalar& color) {
        cv::putText(img, text, cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv::LINE_AA);
        y += step;
    };

    std::string mode_text = "mode=idle";
    if (mode == InputMode::StandWindow) mode_text = "mode=stand_window";
    if (mode == InputMode::RecordStand) mode_text = "mode=record_stand";
    if (mode == InputMode::RecordSit) mode_text = "mode=record_sit";
    put("collector " + mode_text, cv::Scalar(0, 255, 255));
    put("subject=" + subject.id + " target=" + std::to_string(target_idx), cv::Scalar(255, 255, 255));

    std::ostringstream ref;
    ref << "height_ref_mm=";
    if (isValidMm(subject.height_ref_mm)) {
        ref << std::fixed << std::setprecision(1) << subject.height_ref_mm;
    } else {
        ref << "N/A";
    }
    ref << " confirmed=" << (subject.height_ref_confirmed ? "Y" : "N");
    put(ref.str(), cv::Scalar(200, 255, 200));

    std::ostringstream cur;
    cur << "current_best_h=";
    if (isValidMm(latest_best_height)) cur << std::fixed << std::setprecision(1) << latest_best_height;
    else cur << "N/A";
    cur << " records=" << subject.records.size();
    put(cur.str(), cv::Scalar(255, 220, 200));

    std::string na_txt = "nose-ankle M(L/R):";
    na_txt += (isValidMm(na_l_meas) ? cv::format("%.1f", na_l_meas) : "N/A");
    na_txt += "/";
    na_txt += (isValidMm(na_r_meas) ? cv::format("%.1f", na_r_meas) : "N/A");
    na_txt += " E:";
    na_txt += (isValidMm(na_l_est) ? cv::format("%.1f", na_l_est) : "N/A");
    na_txt += "/";
    na_txt += (isValidMm(na_r_est) ? cv::format("%.1f", na_r_est) : "N/A");
    put(na_txt, cv::Scalar(160, 255, 255));

    std::string sh_txt = "shoulder M/E:";
    sh_txt += (isValidMm(shoulder_meas) ? cv::format("%.1f", shoulder_meas) : "N/A");
    sh_txt += "/";
    sh_txt += (isValidMm(shoulder_est) ? cv::format("%.1f", shoulder_est) : "N/A");
    put(sh_txt, cv::Scalar(255, 200, 120));

    put("keys: h input-height | b stand-rec | c sit-rec | n next | r reset | q quit",
        cv::Scalar(180, 180, 180));
}

}  // namespace

int main(int argc, char** argv) try {
    CliOptions cli;
    if (!parseCli(argc, argv, cli)) return 1;
    if (cli.show_help) {
        printUsage(argv[0]);
        return 0;
    }

    if (cli.session_id.empty()) {
        cli.session_id = currentSessionId();
    }

    const std::filesystem::path session_dir = std::filesystem::path(cli.out_dir) / cli.session_id;
    std::filesystem::create_directories(session_dir);
    const std::filesystem::path depth_dump_dir = session_dir / "depth_input_u16";
    const std::filesystem::path kps2d_dump_dir = session_dir / "kps2d";
    std::filesystem::create_directories(depth_dump_dir);
    std::filesystem::create_directories(kps2d_dump_dir);

    const std::filesystem::path frame_csv_path = session_dir / "frame_samples.csv";
    const std::filesystem::path summary_csv_path = session_dir / "subject_summary.csv";

    std::ofstream frame_csv(frame_csv_path);
    std::ofstream summary_csv(summary_csv_path);
    if (!frame_csv.is_open() || !summary_csv.is_open()) {
        std::cerr << "failed to open output csv files under: " << session_dir << std::endl;
        return 1;
    }
    writeFrameHeader(frame_csv);
    writeSummaryHeader(summary_csv);

    // Start Orbbec stream first; use first depth frame valueScale as default camera depth scale.
    ob::Pipeline ob_pipe;
    auto ob_cfg = std::make_shared<ob::Config>();
    ob_cfg->enableVideoStream(OB_STREAM_DEPTH, cli.width, cli.height, cli.fps, OB_FORMAT_ANY);

    auto sensor_list = ob_pipe.getDevice()->getSensorList();
    bool has_ir = false;
    for (uint32_t i = 0; i < sensor_list->getCount(); ++i) {
        const auto type = sensor_list->getSensorType(i);
        if (type == OB_SENSOR_IR || type == OB_SENSOR_IR_LEFT || type == OB_SENSOR_IR_RIGHT) {
            ob_cfg->enableVideoStream(type, cli.width, cli.height, cli.fps, OB_FORMAT_ANY);
            has_ir = true;
        }
    }
    if (!has_ir) {
        std::cerr << "no IR sensor found on device" << std::endl;
        return 1;
    }

    ob_pipe.enableFrameSync();
    ob_pipe.start(ob_cfg);

    cv::Mat warm_ir;
    cv::Mat warm_depth;
    float sensor_depth_scale = 1.f;
    int64_t warm_ir_idx = -1;
    int64_t warm_depth_idx = -1;
    bool got_warm = false;
    for (int k = 0; k < 80; ++k) {
        auto frameset = ob_pipe.waitForFrameset(120);
        if (!frameset) continue;
        if (getIrDepthMats(frameset, warm_ir, warm_depth, sensor_depth_scale, warm_ir_idx, warm_depth_idx)) {
            got_warm = true;
            break;
        }
    }
    if (!got_warm) {
        std::cerr << "failed to get initial IR+Depth frames from Orbbec" << std::endl;
        ob_pipe.stop();
        return 1;
    }

    float used_depth_scale = sensor_depth_scale;
    if (cli.depth_scale_override > 0.f) used_depth_scale = cli.depth_scale_override;
    std::cout << "[collector] depth_scale sensor=" << sensor_depth_scale
              << " used=" << used_depth_scale << std::endl;

    PersonPipeline::Config cfg;
    cfg.det_onnx = cli.det_model;
    cfg.belt_onnx = cli.belt_model;
    cfg.pose_onnx = cli.pose_model;
    cfg.det_labels = cli.det_labels;
    cfg.belt_labels = cli.belt_labels;
    cfg.mono_model = cli.mono_model;
    cfg.mono_calib_path = cli.mono_calib;
    cfg.mono_is_rknn = (!cfg.mono_model.empty() && cfg.mono_model.find(".rknn") != std::string::npos);
    cfg.cam.depth_scale = used_depth_scale;
    if (!cli.camera_param_file.empty()) {
        std::string camera_error;
        if (!loadCameraParamFromTextFile(cli.camera_param_file, cli.camera_param_profile, cfg.cam, &camera_error)) {
            std::cerr << "failed to load --camera-param-file " << cli.camera_param_file
                      << " profile=" << cli.camera_param_profile
                      << ": " << camera_error << std::endl;
            ob_pipe.stop();
            return 1;
        }
        cfg.cam.depth_scale = used_depth_scale;
        std::cout << "[collector] camera file=" << cli.camera_param_file
                  << " profile=" << cli.camera_param_profile
                  << " " << cameraParamSummary(cfg.cam) << std::endl;
    } else {
        cfg.cam.alignedSize = warm_depth.size();
        std::cout << "[collector] camera default " << cameraParamSummary(cfg.cam) << std::endl;
    }

    PersonPipeline pipeline(cfg);
    if (!pipeline.load()) {
        std::cerr << "failed to load person pipeline models" << std::endl;
        ob_pipe.stop();
        return 1;
    }

    std::cout << "[collector] session_dir=" << session_dir << std::endl;
    std::cout << "[collector] stream_size=" << cli.width << "x" << cli.height
              << " infer_size=" << cli.infer_width << "x" << cli.infer_height << std::endl;
    std::cout << "[collector] keys: h/b/c/n/r/q" << std::endl;
    std::cout << "[collector] skeleton edges=" << kSkeletonEdges.size() << " (COCO17 adjacent)" << std::endl;
    for (const auto& e : kSkeletonEdges) {
        std::cout << "  edge " << e.first << "-" << e.second
                  << " (" << kJointNames[e.first] << "-" << kJointNames[e.second] << ")\n";
    }

    SubjectState subject;
    resetSubjectState(subject, cli.subject_index_start, cli.subject_prefix);

    InputMode mode = InputMode::Idle;
    LockState lock;

    int frame_idx = 0;
    auto session_start = std::chrono::steady_clock::now();

    auto finalize_subject = [&]() {
        if (subject.records.empty() && !subject.height_ref_confirmed &&
            subject.stand_window_height_best_mm.empty()) {
            return;
        }
        const SummaryStats stand_s = summarizeSubjectPosture(subject.records, PostureType::Stand);
        const SummaryStats sit_s = summarizeSubjectPosture(subject.records, PostureType::Sit);
        writeSummaryRow(summary_csv, cli.session_id, subject.id, PostureType::Stand,
                        subject.height_ref_mm, stand_s);
        writeSummaryRow(summary_csv, cli.session_id, subject.id, PostureType::Sit,
                        subject.height_ref_mm, sit_s);
        summary_csv.flush();

        std::cout << "[collector] subject finalized id=" << subject.id
                  << " ref_h=" << (isValidMm(subject.height_ref_mm) ? cv::format("%.1f", subject.height_ref_mm) : "N/A")
                  << " stand_frames=" << stand_s.frame_count
                  << " sit_frames=" << sit_s.frame_count
                  << std::endl;
    };

    while (true) {
        auto frameset = ob_pipe.waitForFrameset(120);
        if (!frameset) continue;

        cv::Mat ir_raw;
        cv::Mat depth_u16;
        float depth_scale = used_depth_scale;
        int64_t ir_idx = -1;
        int64_t depth_idx = -1;
        if (!getIrDepthMats(frameset, ir_raw, depth_u16, depth_scale, ir_idx, depth_idx)) {
            continue;
        }

        if (frame_idx == 0) {
            std::cout << "[collector] first ir=" << ir_raw.cols << "x" << ir_raw.rows
                      << " type=CV_" << ir_raw.depth() << "C" << ir_raw.channels()
                      << " depth=" << depth_u16.cols << "x" << depth_u16.rows
                      << " type=CV_" << depth_u16.depth() << "C" << depth_u16.channels()
                      << " ir_idx=" << ir_idx
                      << " depth_idx=" << depth_idx
                      << std::endl;
        }

        IRImage ir_pair = makeIRPairFromMat(ir_raw);
        if (!ir_pair) {
            continue;
        }
        cv::Mat bgr = ir_pair.ir_bgr;
        cv::Mat ir_model = ir_pair.ir_raw;
        cv::Mat depth_model = depth_u16;
        if (depth_model.size() != bgr.size()) {
            cv::resize(depth_model, depth_model, bgr.size(), 0, 0, cv::INTER_NEAREST);
        }

        const cv::Size infer_size(cli.infer_width, cli.infer_height);
        if (infer_size.width > 0 && infer_size.height > 0 && bgr.size() != infer_size) {
            cv::resize(bgr, bgr, infer_size, 0, 0, cv::INTER_LINEAR);
            cv::resize(ir_model, ir_model, infer_size, 0, 0, cv::INTER_LINEAR);
            cv::resize(depth_model, depth_model, infer_size, 0, 0, cv::INTER_NEAREST);
        }
        if (frame_idx == 0) {
            std::cout << "[collector] first frame model_input "
                      << "bgr=" << bgr.cols << "x" << bgr.rows
                      << " ir=" << ir_model.cols << "x" << ir_model.rows
                      << " depth=" << depth_model.cols << "x" << depth_model.rows
                      << std::endl;
        }

        std::vector<PersonResult> results;
        cv::Mat vis;
        bool ok = false;
        try {
            ok = pipeline.run(bgr, depth_model, ir_model, results);
            if (ok) {
                PipelineVisualizer::draw(results, bgr, vis);
            }
        } catch (const std::exception& e) {
            std::cerr << "[collector] pipeline exception: " << e.what() << std::endl;
        }
        if (!ok) {
            ++frame_idx;
            continue;
        }

        const int target_idx = selectTargetIndex(results, lock);
        const PersonResult* target = (target_idx >= 0) ? &results[target_idx] : nullptr;
        const CameraParam cam_for_frame = scaleCameraForSize(cfg.cam, depth_model.size());
        if (target) {
            lock.has_lock = true;
            lock.track_id = target->behavior_track_id;
            lock.bbox = target->det.bbox;
        } else if (mode == InputMode::Idle) {
            lock = LockState{};
        }

        float latest_best_h = -1.f;
        float latest_best_conf = 0.f;
        std::string latest_best_src = "none";
        float latest_bbox_h = -1.f;
        float shoulder_meas = -1.f;
        float shoulder_est = -1.f;
        float na_l_meas = -1.f;
        float na_r_meas = -1.f;
        float na_l_est = -1.f;
        float na_r_est = -1.f;
        if (target) {
            latest_bbox_h = computeBboxCenterlineHeightMm(target->det.bbox, target->kps2d, depth_model, cam_for_frame);
            (void)computeCurrentBestHeightFormula(*target, mode, latest_best_h, latest_best_conf, latest_best_src);
            shoulder_meas = target->shoulder_dist_mm;
            shoulder_est = target->shoulder_dist_mm_est;

            auto nose_ankle = [&](const std::vector<cv::Point3f>& kps3d, int ankle_idx) -> float {
                if (kps3d.empty() || kps3d.size() <= static_cast<size_t>(ankle_idx)) return -1.f;
                const auto& nose = kps3d[0];
                const auto& ankle = kps3d[ankle_idx];
                const bool nose_ok = std::isfinite(nose.x) && std::isfinite(nose.y) && std::isfinite(nose.z) && nose.z > 1e-3f;
                const bool ankle_ok = std::isfinite(ankle.x) && std::isfinite(ankle.y) && std::isfinite(ankle.z) && ankle.z > 1e-3f;
                if (!nose_ok || !ankle_ok) return -1.f;
                return distanceMm(kps3d[0], kps3d[ankle_idx]);
            };
            na_l_meas = nose_ankle(target->kps3d, 15);
            na_r_meas = nose_ankle(target->kps3d, 16);
            na_l_est = nose_ankle(target->kps3d_est, 15);
            na_r_est = nose_ankle(target->kps3d_est, 16);
        }

        if ((mode == InputMode::RecordStand || mode == InputMode::RecordSit) && target) {
            FrameRecord rec;
            rec.session_id = cli.session_id;
            rec.subject_id = subject.id;
            rec.posture = (mode == InputMode::RecordStand) ? PostureType::Stand : PostureType::Sit;
            rec.frame_idx = frame_idx;
            rec.timestamp_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - session_start).count();
            rec.track_id = target->behavior_track_id;
            rec.bbox = target->det.bbox;
            rec.height_ref_mm = subject.height_ref_mm;
            rec.height_meas_mm = target->height_mm;
            rec.height_meas_conf = std::clamp(target->height_conf, 0.f, 1.f);
            rec.height_est_mm = target->height_mm_est;
            rec.height_est_conf = std::clamp(target->height_conf_est, 0.f, 1.f);
            rec.height_best_mm = latest_best_h;
            rec.height_best_conf = latest_best_conf;
            rec.height_best_src = latest_best_src;
            rec.height_bbox_mm = latest_bbox_h;
            rec.edges_meas_mm = computeEdgeDistancesMm(target->kps3d);
            rec.edges_est_mm = computeEdgeDistancesMm(target->kps3d_est);

            const std::string artifact_stem = frameArtifactStem(rec);
            const std::filesystem::path depth_path = depth_dump_dir / (artifact_stem + "_depth.png");
            const std::filesystem::path kps2d_path = kps2d_dump_dir / (artifact_stem + "_kps2d.csv");
            if (cv::imwrite(depth_path.string(), depth_model)) {
                rec.depth_path = depth_path.lexically_relative(session_dir).string();
            } else {
                std::cerr << "[collector] failed to save depth image: " << depth_path << std::endl;
            }
            if (writeKeypoints2dCsv(kps2d_path, target->kps2d)) {
                rec.kps2d_path = kps2d_path.lexically_relative(session_dir).string();
            } else {
                std::cerr << "[collector] failed to save 2D keypoints: " << kps2d_path << std::endl;
            }

            writeFrameRecord(frame_csv, rec);
            frame_csv.flush();
            subject.records.push_back(rec);
        }

        cv::Mat show = vis.empty() ? bgr : vis;
        drawStatusOverlay(show,
                          subject,
                          mode,
                          target_idx,
                          latest_best_h,
                          shoulder_meas,
                          shoulder_est,
                          na_l_meas,
                          na_r_meas,
                          na_l_est,
                          na_r_est);

        if (!cli.no_display) {
            cv::Mat depth_vis = makeRawDepthVis(depth_model, cam_for_frame.depth_scale);
            cv::Mat point_cloud_vis = makePointCloudVis(depth_model,
                                                       cam_for_frame,
                                                       target ? &target->kps3d : nullptr,
                                                       target ? &target->kps3d_est : nullptr);
            cv::Mat show_vis;
            cv::resize(show, show_vis, cv::Size(show.cols * 2, show.rows * 2), 0, 0, cv::INTER_LINEAR);
            cv::imshow("height_param_collector", show_vis);
            cv::imshow("height_param_collector_depth_input", depth_vis);
            cv::imshow("height_param_collector_pointcloud", point_cloud_vis);
            const int key = cv::waitKey(1) & 0xff;
            if (key == 'q' || key == 27) {
                break;
            } else if (key == 'h') {
                mode = InputMode::Idle;
                (void)promptManualHeightReference(subject);
            } else if (key == 'b') {
                if (mode == InputMode::RecordStand) {
                    mode = InputMode::Idle;
                    std::cout << "[collector] stop stand recording" << std::endl;
                } else {
                    if (!subject.height_ref_confirmed) {
                        std::cout << "[collector] warning: reference height not confirmed yet (press h to input manually)" << std::endl;
                    }
                    mode = InputMode::RecordStand;
                    std::cout << "[collector] start stand recording" << std::endl;
                }
            } else if (key == 'c') {
                if (mode == InputMode::RecordSit) {
                    mode = InputMode::Idle;
                    std::cout << "[collector] stop sit recording" << std::endl;
                } else {
                    if (!subject.height_ref_confirmed) {
                        std::cout << "[collector] warning: reference height not confirmed yet (press h to input manually)" << std::endl;
                    }
                    mode = InputMode::RecordSit;
                    std::cout << "[collector] start sit recording" << std::endl;
                }
            } else if (key == 'n') {
                finalize_subject();
                resetSubjectState(subject, subject.index + 1, cli.subject_prefix);
                lock = LockState{};
                mode = InputMode::Idle;
                std::cout << "[collector] switch to next subject: " << subject.id << std::endl;
            } else if (key == 'r') {
                resetSubjectState(subject, subject.index, cli.subject_prefix);
                lock = LockState{};
                mode = InputMode::Idle;
                std::cout << "[collector] reset current subject" << std::endl;
            }
        }

        ++frame_idx;
        if (cli.max_frames > 0 && frame_idx >= cli.max_frames) {
            std::cout << "[collector] reached max frames: " << cli.max_frames << std::endl;
            break;
        }
    }

    finalize_subject();
    if (!cli.no_display) {
        cv::destroyAllWindows();
    }
    ob_pipe.stop();

    std::cout << "[collector] done. frame_csv=" << frame_csv_path
              << " summary_csv=" << summary_csv_path << std::endl;
    return 0;
}
catch (const ob::Error& e) {
    std::cerr << "Orbbec SDK error:\n"
              << "  function: " << e.getFunction() << "\n"
              << "  args:     " << e.getArgs() << "\n"
              << "  message:  " << e.what() << "\n"
              << "  type:     " << e.getExceptionType() << std::endl;
    return 1;
}
catch (const std::exception& e) {
    std::cerr << "Unhandled exception: " << e.what() << std::endl;
    return 1;
}

/*
cmake --build build_onnx --target height_param_collector_app -j4
 ./build_onnx/pipeline/height_param_collector_app   models/FastestDet/FastestDet.onnx   models/mobilenetv3/mobilenetv3_small.onnx   models/rtmpose/rtmpose-ort/rtmpose-mm/end2end.onnx   --det-labels modules/FastestDet/label.txt   --belt-labels modules/mobilenetv3/label.txt   --mono-model models/lite-mono/lite_mono_full.onnx
*/
