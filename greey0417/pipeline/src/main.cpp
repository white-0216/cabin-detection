#include "live_frame.h"
#include <iostream>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include <deque>
#include <map>
#include <filesystem>
#include <mutex>
#include <thread>

#include <opencv2/opencv.hpp>

#include "person_pipeline.h"
#include "pipeline_visualizer.h"
#include "ir_to_bgr.h"
#include "ui_state.h"
#include "camera_param_io.h"

namespace {

enum class InputMode {
    Image,
    Video,
    Camera,
    IRDir,
};

struct CliOptions {
    std::string det_model;
    std::string belt_model;
    std::string pose_model;
    int det_person_cls{-1};

    InputMode mode{InputMode::Image};
    bool mode_explicit{false};
    std::string image_path;
    std::string video_path;
    std::string ir_dir_path;
    std::string depth_dir_path;
    int camera_id{0};
    float camera_fps{15.f};

    std::string depth_path;
    std::string depth_video_path;
    std::string det_labels;
    std::string belt_labels;
    std::string babyseat_dir_model;
    std::string babyseat_dir_labels;
    std::string age_model;
    std::string gender_model;
    std::string age_labels;
    std::string gender_labels;
    std::string face_model;
    std::string mono_model;
    std::string mono_depth_model;
    std::string mono_calib;
    std::string camera_param_file;
    std::string camera_param_profile{"ir"};
    std::string bodytype_model_path{"models/bodytype/bodytype_cluster_model.yml"};
    std::string ui_state_file{"ui_state.json"};

    std::string save_video_path;
    std::string save_debug_images_dir;
    int max_frames{-1};
    float cls_crop_expand_ratio{0.1f};
    float age_gender_crop_expand_ratio{0.12f};
    float age_score_threshold{0.f};
    float gender_score_threshold{0.f};
    bool no_display{false};
    bool select_dashboard_roi{false};
    bool select_front_seat_roi{false};
    std::string front_seat_roi_file{"front_seat_roi.txt"};
    bool bodytype_calib_driver{false};
    std::string bodytype_calib_seat{"front_left"};
    std::string bodytype_calib_file{"models/bodytype/bodytype_runtime_coordinate_calib.yml"};
    int bodytype_calib_samples{30};
    bool show_help{false};
};

void printUsage(const char* prog) {
    std::cout
        << "Usage:\n"
        << "  " << prog << " <det.rknn/onnx> <belt.rknn/onnx> <pose.rknn/onnx> <image> "
           "[depth.png] [det_labels.txt] [belt_labels.txt] [lite_mono_model.(onnx|rknn)] [mono_calib.json]\n"
        << "  " << prog << " <det> <belt> <pose> --image <image> [options]\n"
        << "  " << prog << " <det> <belt> <pose> --video <video_path> [options]\n"
        << "  " << prog << " <det> <belt> <pose> --ir-dir <ir_dir> [--depth-dir <depth_dir>] [options]\n"
        << "  " << prog << " <det> <belt> <pose> --camera [camera_id] [options]\n"
        << "\nOptions:\n"
        << "  --depth <depth.png>          Optional depth map (single file, reused for all frames)\n"
        << "  --depth-video <depth.mp4>    Optional per-frame depth video (video/camera modes)\n"
        << "  --ir-dir <dir>               IR image sequence directory (single-channel preferred)\n"
        << "  --depth-dir <dir>            Depth image sequence directory aligned with --ir-dir\n"
        << "  --camera-fps <f>             Requested V4L2 camera fps, default 15\n"
        << "  --det-labels <path>\n"
        << "  --det-person-cls <id>       Class id treated as person/passenger\n"
        << "  --belt-labels <path>\n"
        << "  --babyseat-dir-model <path>\n"
        << "  --babyseat-dir-labels <path>\n"
        << "  --age-model <path>\n"
        << "  --gender-model <path>\n"
        << "  --age-labels <path|csv>\n"
        << "  --gender-labels <path|csv>\n"
        << "  --cls-crop-expand-ratio <f> Classification crop expand ratio, default 0.1\n"
        << "  --age-gender-crop-expand-ratio <f> Age/gender crop expand ratio, default 0.12\n"
        << "  --age-thr <f>                Age confidence threshold in [0,1], default 0.0\n"
        << "  --gender-thr <f>             Gender confidence threshold in [0,1], default 0.0\n"
        << "  --face-model <path|dir>       UltraFace model path or MTCNN model directory\n"
        << "  --mono-model <path>\n"
        << "  --mono-depth-model <path> Optional split Lite-Mono depth RKNN paired with --mono-model encoder\n"
        << "  --mono-calib <path>\n"
        << "  --camera-param-file <path> Load camera intrinsics/distortion from cam_param.txt-style file\n"
        << "  --camera-param-profile <rgb|ir> Select profile inside --camera-param-file, default ir\n"
        << "  --bodytype-model <path>    Body type prototype model YAML, default models/bodytype/bodytype_cluster_model.yml\n"
        << "  --bodytype-calib-driver Prompt for driver/front_left P5/P50/P95 and adapt standard centers to current scene\n"
        << "  --bodytype-calib-front-left Deprecated alias of --bodytype-calib-driver\n"
        << "  --bodytype-calib-seat <front_left|front_right|auto> Seat used as startup bodytype anchor, default front_left\n"
        << "  --bodytype-calib-file <path> Save scene-adapted bodytype model, default models/bodytype/bodytype_runtime_coordinate_calib.yml\n"
        << "  --bodytype-calib-samples <N> Valid anchor-seat samples used for scene-center adaptation, default 30\n"
        << "  --ui-state-file <path>      Write UI JSON state for ui.html, default ./ui_state.json\n"
        << "  --front-seat-roi-file <path> Load/save startup ROI boxes, default ./front_seat_roi.txt\n"
        << "  --save-video <out.mp4>       Save visualization for video/camera mode\n"
        << "  --save-debug-images <dir>    Save each model's input images with results in filenames\n"
        << "  --select-front-seat-roi      At startup, manually box driver(front_left) then codriver(front_right) ROI\n"
        << "  --select-dashboard-roi       After first inference, manually pick 4 ROI points on visualization\n"
        << "  --max-frames <N>             Stop after N frames in video/camera mode\n"
        << "  --no-display                 Disable imshow window in video/camera mode\n"
        << "  -h, --help\n";
}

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

bool parseCli(int argc, char** argv, CliOptions& opt) {
    if (argc == 2) {
        std::string arg = argv[1];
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

    std::vector<std::string> positional_tail;
    for (int i = 4; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            opt.show_help = true;
            return true;
        } else if (arg == "--image") {
            if (!needValue(i, argc, arg)) return false;
            opt.mode = InputMode::Image;
            opt.mode_explicit = true;
            opt.image_path = argv[++i];
        } else if (arg == "--video") {
            if (!needValue(i, argc, arg)) return false;
            opt.mode = InputMode::Video;
            opt.mode_explicit = true;
            opt.video_path = argv[++i];
        } else if (arg == "--ir-dir") {
            if (!needValue(i, argc, arg)) return false;
            opt.mode = InputMode::IRDir;
            opt.mode_explicit = true;
            opt.ir_dir_path = argv[++i];
        } else if (arg == "--depth-dir") {
            if (!needValue(i, argc, arg)) return false;
            opt.depth_dir_path = argv[++i];
        } else if (arg == "--camera-fps") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseFloat(argv[++i], opt.camera_fps) ||
                opt.camera_fps <= 0.f || opt.camera_fps > 120.f) {
                std::cerr << "invalid --camera-fps value" << std::endl;
                return false;
            }
        } else if (arg == "--camera") {
            opt.mode = InputMode::Camera;
            opt.mode_explicit = true;
            if (i + 1 < argc) {
                std::string next = argv[i + 1];
                if (next.rfind("--", 0) != 0) {
                    if (!parseInt(next, opt.camera_id)) {
                        std::cerr << "invalid camera id: " << next << std::endl;
                        return false;
                    }
                    ++i;
                }
            }
        } else if (arg == "--depth") {
            if (!needValue(i, argc, arg)) return false;
            opt.depth_path = argv[++i];
        } else if (arg == "--depth-video") {
            if (!needValue(i, argc, arg)) return false;
            opt.depth_video_path = argv[++i];
        } else if (arg == "--det-labels") {
            if (!needValue(i, argc, arg)) return false;
            opt.det_labels = argv[++i];
        } else if (arg == "--det-person-cls") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseInt(argv[++i], opt.det_person_cls) || opt.det_person_cls < 0) {
                std::cerr << "invalid --det-person-cls value" << std::endl;
                return false;
            }
        } else if (arg == "--belt-labels") {
            if (!needValue(i, argc, arg)) return false;
            opt.belt_labels = argv[++i];
        } else if (arg == "--babyseat-dir-model") {
            if (!needValue(i, argc, arg)) return false;
            opt.babyseat_dir_model = argv[++i];
        } else if (arg == "--babyseat-dir-labels") {
            if (!needValue(i, argc, arg)) return false;
            opt.babyseat_dir_labels = argv[++i];
        } else if (arg == "--age-model") {
            if (!needValue(i, argc, arg)) return false;
            opt.age_model = argv[++i];
        } else if (arg == "--gender-model") {
            if (!needValue(i, argc, arg)) return false;
            opt.gender_model = argv[++i];
        } else if (arg == "--age-gender-model") {
            std::cerr << "--age-gender-model is no longer supported; use --age-model and --gender-model"
                      << std::endl;
            return false;
        } else if (arg == "--age-labels") {
            if (!needValue(i, argc, arg)) return false;
            opt.age_labels = argv[++i];
        } else if (arg == "--gender-labels") {
            if (!needValue(i, argc, arg)) return false;
            opt.gender_labels = argv[++i];
        } else if (arg == "--cls-crop-expand-ratio") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseFloat(argv[++i], opt.cls_crop_expand_ratio) ||
                opt.cls_crop_expand_ratio < 0.f || opt.cls_crop_expand_ratio > 1.f) {
                std::cerr << "invalid --cls-crop-expand-ratio value" << std::endl;
                return false;
            }
        } else if (arg == "--age-gender-crop-expand-ratio") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseFloat(argv[++i], opt.age_gender_crop_expand_ratio) ||
                opt.age_gender_crop_expand_ratio < 0.f || opt.age_gender_crop_expand_ratio > 1.f) {
                std::cerr << "invalid --age-gender-crop-expand-ratio value" << std::endl;
                return false;
            }
        } else if (arg == "--age-thr") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseFloat(argv[++i], opt.age_score_threshold) ||
                opt.age_score_threshold < 0.f || opt.age_score_threshold > 1.f) {
                std::cerr << "invalid --age-thr value" << std::endl;
                return false;
            }
        } else if (arg == "--gender-thr") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseFloat(argv[++i], opt.gender_score_threshold) ||
                opt.gender_score_threshold < 0.f || opt.gender_score_threshold > 1.f) {
                std::cerr << "invalid --gender-thr value" << std::endl;
                return false;
            }
        } else if (arg == "--face-model") {
            if (!needValue(i, argc, arg)) return false;
            opt.face_model = argv[++i];
        } else if (arg == "--mono-model") {
            if (!needValue(i, argc, arg)) return false;
            opt.mono_model = argv[++i];
        } else if (arg == "--mono-depth-model") {
            if (!needValue(i, argc, arg)) return false;
            opt.mono_depth_model = argv[++i];
        } else if (arg == "--mono-calib") {
            if (!needValue(i, argc, arg)) return false;
            opt.mono_calib = argv[++i];
        } else if (arg == "--camera-param-file") {
            if (!needValue(i, argc, arg)) return false;
            opt.camera_param_file = argv[++i];
        } else if (arg == "--camera-param-profile") {
            if (!needValue(i, argc, arg)) return false;
            opt.camera_param_profile = argv[++i];
        } else if (arg == "--bodytype-model") {
            if (!needValue(i, argc, arg)) return false;
            opt.bodytype_model_path = argv[++i];
        } else if (arg == "--bodytype-calib-driver" || arg == "--bodytype-calib-front-left") {
            opt.bodytype_calib_driver = true;
        } else if (arg == "--bodytype-calib-seat") {
            if (!needValue(i, argc, arg)) return false;
            opt.bodytype_calib_seat = argv[++i];
            std::transform(opt.bodytype_calib_seat.begin(),
                           opt.bodytype_calib_seat.end(),
                           opt.bodytype_calib_seat.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (opt.bodytype_calib_seat != "front_left" &&
                opt.bodytype_calib_seat != "front_right" &&
                opt.bodytype_calib_seat != "auto") {
                std::cerr << "invalid --bodytype-calib-seat value, expected front_left/front_right/auto" << std::endl;
                return false;
            }
        } else if (arg == "--bodytype-calib-file") {
            if (!needValue(i, argc, arg)) return false;
            opt.bodytype_calib_file = argv[++i];
        } else if (arg == "--bodytype-calib-samples") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseInt(argv[++i], opt.bodytype_calib_samples) ||
                opt.bodytype_calib_samples <= 0 || opt.bodytype_calib_samples > 120) {
                std::cerr << "invalid --bodytype-calib-samples value" << std::endl;
                return false;
            }
        } else if (arg == "--ui-state-file") {
            if (!needValue(i, argc, arg)) return false;
            opt.ui_state_file = argv[++i];
        } else if (arg == "--front-seat-roi-file") {
            if (!needValue(i, argc, arg)) return false;
            opt.front_seat_roi_file = argv[++i];
        } else if (arg == "--save-video") {
            if (!needValue(i, argc, arg)) return false;
            opt.save_video_path = argv[++i];
        } else if (arg == "--save-debug-images") {
            if (!needValue(i, argc, arg)) return false;
            opt.save_debug_images_dir = argv[++i];
        } else if (arg == "--select-front-seat-roi") {
            opt.select_front_seat_roi = true;
        } else if (arg == "--select-dashboard-roi") {
            opt.select_dashboard_roi = true;
        } else if (arg == "--max-frames") {
            if (!needValue(i, argc, arg)) return false;
            if (!parseInt(argv[++i], opt.max_frames) || opt.max_frames <= 0) {
                std::cerr << "invalid --max-frames value" << std::endl;
                return false;
            }
        } else if (arg == "--no-display") {
            opt.no_display = true;
        } else if (arg.rfind("--", 0) == 0) {
            std::cerr << "unknown option: " << arg << std::endl;
            return false;
        } else {
            positional_tail.push_back(arg);
        }
    }

    if (!opt.mode_explicit) {
        if (positional_tail.empty()) {
            std::cerr << "missing input source, expected image path or --video/--camera" << std::endl;
            return false;
        }
        opt.mode = InputMode::Image;
        opt.image_path = positional_tail[0];
        if (positional_tail.size() > 1) opt.depth_path = positional_tail[1];
        if (positional_tail.size() > 2) opt.det_labels = positional_tail[2];
        if (positional_tail.size() > 3) opt.belt_labels = positional_tail[3];
        if (positional_tail.size() > 4) opt.mono_model = positional_tail[4];
        if (positional_tail.size() > 5) opt.mono_calib = positional_tail[5];
        if (positional_tail.size() > 6) {
            std::cerr << "too many positional arguments" << std::endl;
            return false;
        }
    } else if (!positional_tail.empty()) {
        std::cerr << "unexpected positional arguments with explicit input mode" << std::endl;
        return false;
    }

    if (opt.mode == InputMode::Image && opt.image_path.empty()) {
        std::cerr << "--image requires a valid path" << std::endl;
        return false;
    }
    if (opt.mode == InputMode::Video && opt.video_path.empty()) {
        std::cerr << "--video requires a valid path" << std::endl;
        return false;
    }
    if (opt.mode == InputMode::IRDir && opt.ir_dir_path.empty()) {
        std::cerr << "--ir-dir requires a valid directory" << std::endl;
        return false;
    }
    if (!opt.depth_path.empty() && !opt.depth_video_path.empty()) {
        std::cerr << "--depth and --depth-video are mutually exclusive" << std::endl;
        return false;
    }
    if (opt.mode == InputMode::Image && !opt.depth_video_path.empty()) {
        std::cerr << "--depth-video is only valid in --video/--camera mode" << std::endl;
        return false;
    }
    if (opt.mode != InputMode::IRDir && !opt.depth_dir_path.empty()) {
        std::cerr << "--depth-dir is only valid with --ir-dir" << std::endl;
        return false;
    }
    if (opt.mode == InputMode::IRDir && !opt.depth_video_path.empty()) {
        std::cerr << "--depth-video cannot be used with --ir-dir mode" << std::endl;
        return false;
    }
    if (opt.mode == InputMode::IRDir && !opt.depth_path.empty()) {
        std::cerr << "--depth cannot be used with --ir-dir mode, use --depth-dir instead" << std::endl;
        return false;
    }
    if (opt.select_dashboard_roi && opt.no_display) {
        std::cerr << "--select-dashboard-roi requires display; remove --no-display" << std::endl;
        return false;
    }
    if (opt.select_front_seat_roi && opt.no_display) {
        std::cerr << "--select-front-seat-roi requires display; remove --no-display" << std::endl;
        return false;
    }
    if (opt.bodytype_calib_driver && opt.no_display) {
        std::cerr << "--bodytype-calib-driver requires display or stdin; remove --no-display" << std::endl;
        return false;
    }
    return true;
}

std::string modeName(InputMode mode) {
    switch (mode) {
        case InputMode::Image: return "image";
        case InputMode::Video: return "video";
        case InputMode::Camera: return "camera";
        case InputMode::IRDir: return "ir-dir";
    }
    return "unknown";
}

struct LatestFrameBuffer {
    std::mutex mu;
    std::condition_variable cv;
    cv::Mat latest_frame;
    unsigned long long published_id{0};
    unsigned long long consumed_id{0};
    unsigned long long captured_frames{0};
    unsigned long long dropped_frames{0};
    bool closed{false};
};

bool openCameraV4L2(int camera_id, float target_fps, cv::VideoCapture& cap) {
    if (!cap.open(camera_id, cv::CAP_V4L2)) {
        return false;
    }
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(cv::CAP_PROP_FPS, target_fps);
    return cap.isOpened();
}

std::string cvDepthName(int depth) {
    switch (depth) {
        case CV_8U: return "8U";
        case CV_8S: return "8S";
        case CV_16U: return "16U";
        case CV_16S: return "16S";
        case CV_32S: return "32S";
        case CV_32F: return "32F";
        case CV_64F: return "64F";
        default: return "User";
    }
}

std::string cvTypeString(const cv::Mat& m) {
    if (m.empty()) return "empty";
    return "CV_" + cvDepthName(m.depth()) + "C" + std::to_string(m.channels());
}

void printInputFormatInfo(const std::string& tag,
                          const cv::Mat& raw,
                          const cv::Mat& bgr,
                          const cv::Mat& ir_raw,
                          const std::string& rule) {
    std::cout << "[input-format] " << tag
              << " raw=" << raw.cols << "x" << raw.rows << " " << cvTypeString(raw)
              << " -> bgr=" << bgr.cols << "x" << bgr.rows << " " << cvTypeString(bgr)
              << " ir_raw=" << ir_raw.cols << "x" << ir_raw.rows << " " << cvTypeString(ir_raw)
              << " rule=" << rule
              << std::endl;
}

bool isLikelyGrayLikeBgr(const cv::Mat& bgr) {
    if (bgr.empty() || bgr.type() != CV_8UC3) return false;
    std::vector<cv::Mat> ch(3);
    cv::split(bgr, ch);
    cv::Mat d01, d02, d12;
    cv::absdiff(ch[0], ch[1], d01);
    cv::absdiff(ch[0], ch[2], d02);
    cv::absdiff(ch[1], ch[2], d12);
    const double m01 = cv::mean(d01)[0];
    const double m02 = cv::mean(d02)[0];
    const double m12 = cv::mean(d12)[0];
    const double max_mean_diff = std::max(m01, std::max(m02, m12));
    // Typical compressed IR videos are stored as 3-channel grayscale with tiny channel deltas.
    return max_mean_diff <= 2.0;
}

bool prepareBgrAndIr(const cv::Mat& input, cv::Mat& bgr_out, cv::Mat& ir_raw_out, std::string* rule_out = nullptr) {
    bgr_out.release();
    ir_raw_out.release();
    if (input.empty()) return false;

    if (input.channels() == 1) {
        IRImage ir_img = makeIRPairFromMat(input);
        if (!ir_img) return false;
        bgr_out = ir_img.ir_bgr;
        ir_raw_out = ir_img.ir_raw;
        if (rule_out) *rule_out = "single-channel -> contrast-stretched BGR + original ir_raw";
        return true;
    }

    if (input.channels() == 3) {
        if (isLikelyGrayLikeBgr(input)) {
            cv::Mat gray;
            cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
            IRImage ir_img = makeIRPairFromMat(gray);
            if (!ir_img) return false;
            bgr_out = ir_img.ir_bgr;
            ir_raw_out = ir_img.ir_raw;
            if (rule_out) *rule_out = "BGR(gray-like) -> contrast-stretched BGR + raw gray";
            return true;
        }

        bgr_out = input;
        cv::cvtColor(input, ir_raw_out, cv::COLOR_BGR2GRAY);
        if (rule_out) *rule_out = "BGR(color) -> keep BGR, ir_raw=gray(BGR)";
        return true;
    }

    if (input.channels() == 4) {
        cv::cvtColor(input, bgr_out, cv::COLOR_BGRA2BGR);
        cv::cvtColor(bgr_out, ir_raw_out, cv::COLOR_BGR2GRAY);
        if (rule_out) *rule_out = "BGRA -> BGR, ir_raw=gray(BGR)";
        return true;
    }

    std::cerr << "unsupported input channels: " << input.channels() << std::endl;
    return false;
}

bool prepareDepthU16(const cv::Mat& input, cv::Mat& depth_u16, std::string* rule_out = nullptr) {
    depth_u16.release();
    if (input.empty()) return false;

    cv::Mat single = input;
    std::string rule;
    if (input.channels() > 1) {
        if (input.channels() == 3) {
            cv::cvtColor(input, single, cv::COLOR_BGR2GRAY);
        } else if (input.channels() == 4) {
            cv::cvtColor(input, single, cv::COLOR_BGRA2GRAY);
        } else {
            std::vector<cv::Mat> ch;
            cv::split(input, ch);
            if (ch.empty()) return false;
            single = ch[0];
        }
        rule = "multi-channel -> gray";
    }

    if (single.type() == CV_16UC1) {
        depth_u16 = single;
        if (!rule.empty()) rule += ", ";
        rule += "keep 16UC1";
        if (rule_out) *rule_out = rule;
        return true;
    }
    if (single.type() == CV_8UC1) {
        single.convertTo(depth_u16, CV_16U);
        if (!rule.empty()) rule += ", ";
        rule += "8UC1->16UC1(scale=1)";
        if (rule_out) *rule_out = rule;
        return true;
    }

    cv::Mat single_f;
    single.convertTo(single_f, CV_32F);
    cv::max(single_f, 0.0, single_f);
    single_f.convertTo(depth_u16, CV_16U);
    if (!rule.empty()) rule += ", ";
    rule += cv::format("%s->32F->16UC1", cvTypeString(single).c_str());
    if (rule_out) *rule_out = rule;
    return true;
}

bool hasImageExt(const std::filesystem::path& p) {
    static const std::vector<std::string> kExt = {
        ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".pgm"
    };
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return std::find(kExt.begin(), kExt.end(), ext) != kExt.end();
}

bool naturalNameLess(const std::filesystem::path& pa, const std::filesystem::path& pb) {
    const std::string a = pa.filename().string();
    const std::string b = pb.filename().string();
    size_t i = 0;
    size_t j = 0;
    while (i < a.size() && j < b.size()) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[j]);
        if (std::isdigit(ca) && std::isdigit(cb)) {
            size_t i0 = i;
            size_t j0 = j;
            while (i < a.size() && std::isdigit(static_cast<unsigned char>(a[i]))) ++i;
            while (j < b.size() && std::isdigit(static_cast<unsigned char>(b[j]))) ++j;
            std::string na = a.substr(i0, i - i0);
            std::string nb = b.substr(j0, j - j0);
            size_t za = na.find_first_not_of('0');
            size_t zb = nb.find_first_not_of('0');
            na = (za == std::string::npos) ? "0" : na.substr(za);
            nb = (zb == std::string::npos) ? "0" : nb.substr(zb);
            if (na.size() != nb.size()) return na.size() < nb.size();
            if (na != nb) return na < nb;
            continue;
        }
        char la = static_cast<char>(std::tolower(ca));
        char lb = static_cast<char>(std::tolower(cb));
        if (la != lb) return la < lb;
        ++i;
        ++j;
    }
    return a.size() < b.size();
}

bool collectImageFiles(const std::string& dir_path, std::vector<std::filesystem::path>& out_files) {
    namespace fs = std::filesystem;
    out_files.clear();
    fs::path dir(dir_path);
    if (!fs::exists(dir) || !fs::is_directory(dir)) {
        std::cerr << "invalid image directory: " << dir_path << std::endl;
        return false;
    }
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (!entry.is_regular_file()) continue;
        const fs::path p = entry.path();
        if (!hasImageExt(p)) continue;
        out_files.push_back(p);
    }
    std::sort(out_files.begin(), out_files.end(), naturalNameLess);
    if (out_files.empty()) {
        std::cerr << "no image files found in directory: " << dir_path << std::endl;
        return false;
    }
    return true;
}

bool buildDepthFilePairs(const std::vector<std::filesystem::path>& ir_files,
                         const std::string& depth_dir_path,
                         std::vector<std::filesystem::path>& depth_files_out) {
    depth_files_out.assign(ir_files.size(), std::filesystem::path{});
    if (depth_dir_path.empty()) {
        return true;
    }

    std::vector<std::filesystem::path> depth_files;
    if (!collectImageFiles(depth_dir_path, depth_files)) {
        return false;
    }

    std::map<std::string, std::filesystem::path> by_name;
    for (const auto& p : depth_files) {
        by_name[p.filename().string()] = p;
    }

    bool all_by_name = true;
    for (size_t i = 0; i < ir_files.size(); ++i) {
        const auto& irp = ir_files[i];
        auto it = by_name.find(irp.filename().string());
        if (it == by_name.end()) {
            all_by_name = false;
            break;
        }
        depth_files_out[i] = it->second;
    }
    if (all_by_name) {
        return true;
    }

    const size_t pair_n = std::min(ir_files.size(), depth_files.size());
    for (size_t i = 0; i < pair_n; ++i) {
        depth_files_out[i] = depth_files[i];
    }
    std::cerr << "[warn] depth-dir filenames do not fully match ir-dir; fallback to index pairing"
              << " ir=" << ir_files.size()
              << " depth=" << depth_files.size()
              << " paired=" << pair_n
              << std::endl;
    return true;
}

struct FrontSeatRoiSelection {
    bool has_front_left{false};
    bool has_front_right{false};
    cv::Rect2f front_left_norm{};
    cv::Rect2f front_right_norm{};
};

bool isValidNormRect(const cv::Rect2f& rect) {
    return std::isfinite(rect.x) && std::isfinite(rect.y) &&
           std::isfinite(rect.width) && std::isfinite(rect.height) &&
           rect.width > 1e-6f && rect.height > 1e-6f;
}

cv::Rect2f sanitizeNormRect(const cv::Rect2f& rect) {
    const float x1 = std::clamp(rect.x, 0.f, 1.f);
    const float y1 = std::clamp(rect.y, 0.f, 1.f);
    const float x2 = std::clamp(rect.x + rect.width, 0.f, 1.f);
    const float y2 = std::clamp(rect.y + rect.height, 0.f, 1.f);
    if (!(x2 > x1 && y2 > y1)) {
        return cv::Rect2f();
    }
    return cv::Rect2f(x1, y1, x2 - x1, y2 - y1);
}

std::string trimCopy(const std::string& text) {
    size_t begin = 0;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin]))) {
        ++begin;
    }
    size_t end = text.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) {
        --end;
    }
    return text.substr(begin, end - begin);
}

bool parseNormRectText(const std::string& text, cv::Rect2f& out_rect) {
    float x1 = 0.f;
    float y1 = 0.f;
    float x2 = 0.f;
    float y2 = 0.f;
    if (std::sscanf(text.c_str(), "%f,%f,%f,%f", &x1, &y1, &x2, &y2) != 4) {
        return false;
    }
    out_rect = sanitizeNormRect(cv::Rect2f(x1, y1, x2 - x1, y2 - y1));
    return isValidNormRect(out_rect);
}

cv::Rect2f normalizeRect(const cv::Rect& rect, const cv::Size& size) {
    if (rect.area() <= 0 || size.width <= 0 || size.height <= 0) {
        return cv::Rect2f();
    }
    const cv::Rect clipped = clampRect(rect, size);
    if (clipped.area() <= 0) {
        return cv::Rect2f();
    }
    const float x1 = static_cast<float>(clipped.x) / static_cast<float>(size.width);
    const float y1 = static_cast<float>(clipped.y) / static_cast<float>(size.height);
    const float x2 = static_cast<float>(clipped.x + clipped.width) / static_cast<float>(size.width);
    const float y2 = static_cast<float>(clipped.y + clipped.height) / static_cast<float>(size.height);
    return sanitizeNormRect(cv::Rect2f(x1, y1, x2 - x1, y2 - y1));
}

std::string formatNormalizedRect(const cv::Rect2f& rect) {
    if (!isValidNormRect(rect)) {
        return "";
    }
    return cv::format("%.4f,%.4f,%.4f,%.4f",
                      rect.x, rect.y,
                      rect.x + rect.width,
                      rect.y + rect.height);
}

void applyFrontSeatRoiSelection(PersonPipeline& pipeline, const FrontSeatRoiSelection& selection) {
    pipeline.clearFrontSeatRoiNorm();
    if (selection.has_front_left && isValidNormRect(selection.front_left_norm)) {
        pipeline.setFrontLeftSeatRoiNorm(selection.front_left_norm);
    }
    if (selection.has_front_right && isValidNormRect(selection.front_right_norm)) {
        pipeline.setFrontRightSeatRoiNorm(selection.front_right_norm);
    }
}

void logFrontSeatRoiSelection(const FrontSeatRoiSelection& selection, const char* source) {
    std::cout << "[front-seat-roi] source=" << source;
    if (selection.has_front_left) {
        std::cout << " front_left=" << formatNormalizedRect(selection.front_left_norm);
    }
    if (selection.has_front_right) {
        std::cout << " front_right=" << formatNormalizedRect(selection.front_right_norm);
    }
    std::cout << std::endl;
    if (selection.has_front_left) {
        std::cout << "[front-seat-roi] export DMS_FRONT_LEFT_ROI="
                  << formatNormalizedRect(selection.front_left_norm) << std::endl;
    }
    if (selection.has_front_right) {
        std::cout << "[front-seat-roi] export DMS_FRONT_RIGHT_ROI="
                  << formatNormalizedRect(selection.front_right_norm) << std::endl;
    }
}

bool loadFrontSeatRoiFile(const std::string& path, FrontSeatRoiSelection& out) {
    out = FrontSeatRoiSelection{};
    if (path.empty()) {
        return false;
    }
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return false;
    }

    bool parsed_any = false;
    std::string line;
    while (std::getline(ifs, line)) {
        const std::string trimmed = trimCopy(line);
        if (trimmed.empty() || trimmed[0] == '#') {
            continue;
        }
        const size_t eq_pos = trimmed.find('=');
        if (eq_pos == std::string::npos) {
            continue;
        }
        const std::string key = trimCopy(trimmed.substr(0, eq_pos));
        const std::string value = trimCopy(trimmed.substr(eq_pos + 1));
        cv::Rect2f rect;
        if (!parseNormRectText(value, rect)) {
            std::cerr << "[front-seat-roi] invalid line in " << path << ": " << trimmed << std::endl;
            continue;
        }
        if (key == "front_left" || key == "driver") {
            out.front_left_norm = rect;
            out.has_front_left = true;
            parsed_any = true;
        } else if (key == "front_right" || key == "codriver") {
            out.front_right_norm = rect;
            out.has_front_right = true;
            parsed_any = true;
        }
    }
    return parsed_any && (out.has_front_left || out.has_front_right);
}

bool saveFrontSeatRoiFile(const std::string& path, const FrontSeatRoiSelection& selection) {
    if (path.empty()) {
        return true;
    }
    std::filesystem::path out_path(path);
    std::error_code ec;
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path(), ec);
        if (ec) {
            std::cerr << "[front-seat-roi] failed to create dir: " << out_path.parent_path() << std::endl;
            return false;
        }
    }
    const std::filesystem::path tmp_path = out_path.string() + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::out | std::ios::trunc);
    if (!ofs.is_open()) {
        std::cerr << "[front-seat-roi] failed to open temp file: " << tmp_path << std::endl;
        return false;
    }
    ofs << "# driver maps to front_left, codriver maps to front_right\n";
    if (selection.has_front_left && isValidNormRect(selection.front_left_norm)) {
        ofs << "front_left=" << formatNormalizedRect(selection.front_left_norm) << "\n";
    }
    if (selection.has_front_right && isValidNormRect(selection.front_right_norm)) {
        ofs << "front_right=" << formatNormalizedRect(selection.front_right_norm) << "\n";
    }
    ofs.close();
    if (!ofs) {
        std::cerr << "[front-seat-roi] failed to write file: " << tmp_path << std::endl;
        return false;
    }
    std::filesystem::rename(tmp_path, out_path, ec);
    if (ec) {
        std::error_code remove_ec;
        std::filesystem::remove(out_path, remove_ec);
        ec.clear();
        std::filesystem::rename(tmp_path, out_path, ec);
    }
    if (ec) {
        std::cerr << "[front-seat-roi] failed to rename temp file to " << out_path << std::endl;
        return false;
    }
    return true;
}

bool selectFrontSeatRoiBoxes(const cv::Mat& preview, FrontSeatRoiSelection& out) {
    out = FrontSeatRoiSelection{};
    if (preview.empty()) {
        return false;
    }

    const std::string window_name = "select_front_seat_roi";
    auto render_prompt = [&](const std::string& title,
                             const std::string& hint,
                             const cv::Rect* existing_rect,
                             const cv::Scalar& existing_color) {
        cv::Mat canvas = preview.clone();
        if (existing_rect && existing_rect->area() > 0) {
            cv::rectangle(canvas, *existing_rect, existing_color, 2);
            cv::putText(canvas, "Saved", existing_rect->tl() + cv::Point(0, -8),
                        cv::FONT_HERSHEY_SIMPLEX, 0.7, existing_color, 2, cv::LINE_AA);
        }
        cv::putText(canvas, title, cv::Point(16, 28),
                    cv::FONT_HERSHEY_SIMPLEX, 0.75, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
        cv::putText(canvas, hint, cv::Point(16, 56),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
        return canvas;
    };

    cv::Rect front_left_rect = cv::selectROI(
        window_name,
        render_prompt("Step 1/2: select DRIVER(front_left) ROI",
                      "Drag box, Enter/Space confirm, c or ESC skip",
                      nullptr,
                      cv::Scalar(0, 0, 0)),
        false,
        false);
    if (front_left_rect.area() <= 0) {
        cv::destroyWindow(window_name);
        return false;
    }

    cv::Rect front_right_rect = cv::selectROI(
        window_name,
        render_prompt("Step 2/2: select CODRIVER(front_right) ROI",
                      "Drag box, Enter/Space confirm, c or ESC skip",
                      &front_left_rect,
                      cv::Scalar(0, 200, 255)),
        false,
        false);
    cv::destroyWindow(window_name);
    if (front_right_rect.area() <= 0) {
        return false;
    }

    out.front_left_norm = normalizeRect(front_left_rect, preview.size());
    out.front_right_norm = normalizeRect(front_right_rect, preview.size());
    out.has_front_left = isValidNormRect(out.front_left_norm);
    out.has_front_right = isValidNormRect(out.front_right_norm);
    return out.has_front_left && out.has_front_right;
}

struct BodyTypeStartupCalibration {
    bool enabled{false};
    bool prompted{false};
    bool active{false};
    bool complete{false};
    std::string anchor_label;
    std::string anchor_seat{"front_left"};
    int required_samples{30};
    std::string output_file;
    BodyTypeModel base_model;
    std::vector<BodyTypeFeatureVector> samples;
};

bool isPositiveFinite(float value) {
    return std::isfinite(value) && value > 1e-3f;
}

std::string normalizeBodyTypeLabel(std::string text) {
    size_t begin = 0;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin]))) {
        ++begin;
    }
    size_t end = text.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) {
        --end;
    }
    text = text.substr(begin, end - begin);
    std::string out;
    out.reserve(text.size());
    for (unsigned char ch : text) {
        if (std::isalnum(ch)) out.push_back(static_cast<char>(std::toupper(ch)));
    }
    if (out == "5") return "P5";
    if (out == "50") return "P50";
    if (out == "95") return "P95";
    if (out == "P5" || out == "P50" || out == "P95") return out;
    return "";
}

std::string bodytypeSeatDisplayName(const std::string& seat) {
    if (seat == "front_left") return "DRIVER(front_left)";
    if (seat == "front_right") return "CODRIVER(front_right)";
    if (seat == "auto") return "AUTO occupied front seat";
    return seat;
}

std::string promptBodyTypeLabelInWindow(const cv::Mat& preview, const std::string& anchor_seat) {
    if (preview.empty()) return "";

    const std::string window_name = "bodytype_startup_calib";
    std::string input;
    while (true) {
        cv::Mat canvas = preview.clone();
        cv::putText(canvas, "Step 3/3: input " + bodytypeSeatDisplayName(anchor_seat) + " true body percentile",
                    cv::Point(16, 28),
                    cv::FONT_HERSHEY_SIMPLEX, 0.68, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
        cv::putText(canvas, "Type P5 / P50 / P95, Enter confirm, ESC skip",
                    cv::Point(16, 56),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
        cv::putText(canvas, "Input: " + (input.empty() ? std::string("_") : input),
                    cv::Point(16, 88),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
        cv::imshow(window_name, canvas);

        const int key = cv::waitKey(0) & 0xff;
        if (key == 27) {
            cv::destroyWindow(window_name);
            return "";
        }
        if (key == 13 || key == 10 || key == ' ') {
            cv::destroyWindow(window_name);
            return input;
        }
        if (key == 8 || key == 127) {
            if (!input.empty()) input.pop_back();
            continue;
        }
        if (std::isalnum(static_cast<unsigned char>(key)) && input.size() < 4) {
            input.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(key))));
        }
    }
}

bool promptBodyTypeStartupCalibration(BodyTypeStartupCalibration& state,
                                      const cv::Mat& preview,
                                      bool use_window) {
    if (!state.enabled || state.prompted || state.complete) {
        return true;
    }
    state.prompted = true;
    if (!state.base_model.loaded) {
        std::cerr << "[bodytype-calib] base bodytype model not loaded; skip startup calibration" << std::endl;
        state.complete = true;
        return true;
    }

    std::string input;
    if (use_window && !preview.empty()) {
        input = promptBodyTypeLabelInWindow(preview, state.anchor_seat);
    } else {
        std::cout << "[bodytype-calib] " << bodytypeSeatDisplayName(state.anchor_seat)
                  << " true percentile (P5/P50/P95, empty to skip): ";
        std::cout.flush();
        if (!std::getline(std::cin, input)) {
            std::cerr << "[bodytype-calib] stdin closed; skip startup calibration" << std::endl;
            state.complete = true;
            return true;
        }
    }

    const std::string label = normalizeBodyTypeLabel(input);
    if (label.empty()) {
        std::cout << "[bodytype-calib] skipped" << std::endl;
        state.complete = true;
        return true;
    }
    state.anchor_label = label;
    state.active = true;
    state.samples.clear();
    std::cout << "[bodytype-calib] anchor_label=" << state.anchor_label
              << " seat=" << state.anchor_seat
              << " samples=" << state.required_samples << std::endl;
    return true;
}

float medianOfValues(std::vector<float> values) {
    if (values.empty()) return -1.f;
    const size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<long>(mid), values.end());
    float med = values[mid];
    if (values.size() % 2 == 0) {
        const auto max_it = std::max_element(values.begin(), values.begin() + static_cast<long>(mid));
        med = 0.5f * (med + *max_it);
    }
    return med;
}

BodyTypeFeatureVector medianBodyTypeFeatures(const std::vector<BodyTypeFeatureVector>& samples) {
    BodyTypeFeatureVector out;
    const size_t feature_count = default_bodytype_feature_names().size();
    out.values.assign(feature_count, -1.f);
    out.valid.assign(feature_count, 0);
    for (size_t j = 0; j < feature_count; ++j) {
        std::vector<float> values;
        values.reserve(samples.size());
        for (const auto& sample : samples) {
            if (j < sample.valid.size() && sample.valid[j] &&
                j < sample.values.size() && isPositiveFinite(sample.values[j])) {
                values.push_back(sample.values[j]);
            }
        }
        const float med = medianOfValues(std::move(values));
        if (isPositiveFinite(med)) {
            out.values[j] = med;
            out.valid[j] = 1;
            ++out.valid_count;
        }
    }
    return out;
}

bool extractSeatBodyTypeFeatures(const std::vector<PersonResult>& results,
                                 const std::string& anchor_seat,
                                 int min_valid_features,
                                 BodyTypeFeatureVector& out_features,
                                 std::string& out_source,
                                 std::string& out_seat) {
    for (const auto& result : results) {
        const bool seat_match = (anchor_seat == "auto")
            ? (result.seat_region == "front_left" || result.seat_region == "front_right")
            : (result.seat_region == anchor_seat);
        if (!seat_match || result.bbox_only) {
            continue;
        }
        BodyTypeFeatureVector estimated = extract_bodytype_features(result.upper_body_adj_dist_mm_est);
        if (estimated.valid_count >= min_valid_features) {
            out_features = std::move(estimated);
            out_source = "est";
            out_seat = result.seat_region;
            return true;
        }
        BodyTypeFeatureVector measured = extract_bodytype_features(result.upper_body_adj_dist_mm);
        if (measured.valid_count >= min_valid_features) {
            out_features = std::move(measured);
            out_source = "meas";
            out_seat = result.seat_region;
            return true;
        }
    }
    return false;
}

bool updateBodyTypeStartupCalibration(BodyTypeStartupCalibration& state,
                                      PersonPipeline& pipeline,
                                      const std::vector<PersonResult>& results) {
    if (!state.enabled || !state.active || state.complete) {
        return true;
    }

    BodyTypeFeatureVector features;
    std::string source;
    std::string sample_seat;
    const int min_valid_features = std::max(1, std::min(3, state.base_model.min_valid_features));
    if (!extractSeatBodyTypeFeatures(results, state.anchor_seat, min_valid_features,
                                     features, source, sample_seat)) {
        std::cout << "[bodytype-calib] waiting for valid "
                  << bodytypeSeatDisplayName(state.anchor_seat)
                  << " features min=" << min_valid_features << std::endl;
        return true;
    }

    state.samples.push_back(std::move(features));
    std::cout << "[bodytype-calib] sample " << state.samples.size()
              << "/" << state.required_samples
              << " seat=" << sample_seat
              << " source=" << source << std::endl;
    if (static_cast<int>(state.samples.size()) < state.required_samples) {
        return true;
    }

    const BodyTypeFeatureVector anchor = medianBodyTypeFeatures(state.samples);
    BodyTypeModel calibrated =
        adapt_bodytype_model_to_anchor(state.base_model, state.anchor_label, anchor);
    if (!calibrated.loaded) {
        std::cerr << "[bodytype-calib] failed to build scene-center calibration"
                  << " valid_features=" << anchor.valid_count
                  << " label=" << state.anchor_label << std::endl;
        state.active = false;
        state.complete = true;
        return false;
    }

    pipeline.setBodyTypeModel(calibrated);
    pipeline.resetTemporalState();
    std::string save_error;
    if (!state.output_file.empty() &&
        !save_bodytype_model(state.output_file, calibrated, &save_error)) {
        std::cerr << "[bodytype-calib] failed to save model "
                  << state.output_file << ": " << save_error << std::endl;
    } else if (!state.output_file.empty()) {
        std::cout << "[bodytype-calib] saved_scene_model=" << state.output_file << std::endl;
    }
    std::cout << "[bodytype-calib] complete label=" << state.anchor_label
              << " mode=standard_centers_to_current_scene"
              << " valid_features=" << anchor.valid_count << std::endl;
    state.active = false;
    state.complete = true;
    return true;
}

struct RoiSelectionState {
    cv::Mat base_image;
    std::vector<cv::Point> points;
};

static RoiSelectionState* g_roi_selection_state = nullptr;

void onRoiSelectionMouse(int event, int x, int y, int, void*) {
    if (!g_roi_selection_state) return;
    if (event == cv::EVENT_LBUTTONDOWN) {
        if (g_roi_selection_state->points.size() < 4) {
            g_roi_selection_state->points.emplace_back(x, y);
        }
    } else if (event == cv::EVENT_RBUTTONDOWN) {
        if (!g_roi_selection_state->points.empty()) {
            g_roi_selection_state->points.pop_back();
        }
    }
}

std::vector<cv::Point> orderPolygonClockwise(const std::vector<cv::Point>& pts) {
    if (pts.size() < 3) return pts;
    cv::Point2f center(0.f, 0.f);
    for (const auto& p : pts) {
        center.x += static_cast<float>(p.x);
        center.y += static_cast<float>(p.y);
    }
    center.x /= static_cast<float>(pts.size());
    center.y /= static_cast<float>(pts.size());

    std::vector<std::pair<float, cv::Point>> items;
    items.reserve(pts.size());
    for (const auto& p : pts) {
        float ang = std::atan2(static_cast<float>(p.y) - center.y,
                               static_cast<float>(p.x) - center.x);
        items.emplace_back(ang, p);
    }
    std::sort(items.begin(), items.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<cv::Point> out;
    out.reserve(items.size());
    for (const auto& item : items) out.push_back(item.second);
    return out;
}

std::vector<cv::Point2f> normalizePolygonPoints(const std::vector<cv::Point>& pts,
                                                const cv::Size& size) {
    std::vector<cv::Point2f> out;
    if (size.width <= 0 || size.height <= 0) return out;
    out.reserve(pts.size());
    const float width = static_cast<float>(size.width);
    const float height = static_cast<float>(size.height);
    for (const auto& p : pts) {
        out.emplace_back(std::clamp(static_cast<float>(p.x) / width, 0.f, 1.f),
                         std::clamp(static_cast<float>(p.y) / height, 0.f, 1.f));
    }
    return out;
}

std::string formatNormalizedPolygon(const std::vector<cv::Point2f>& poly) {
    std::string out;
    bool first = true;
    for (const auto& p : poly) {
        if (!first) out += ",";
        first = false;
        out += cv::format("%.4f,%.4f", p.x, p.y);
    }
    return out;
}

bool selectDashboardRoiPolygon(const cv::Mat& preview, std::vector<cv::Point2f>& out_norm_poly) {
    out_norm_poly.clear();
    if (preview.empty()) return false;

    RoiSelectionState state;
    state.base_image = preview.clone();
    const std::string window_name = "select_dashboard_roi";
    g_roi_selection_state = &state;
    cv::namedWindow(window_name, cv::WINDOW_NORMAL);
    cv::setMouseCallback(window_name, onRoiSelectionMouse);

    bool confirmed = false;
    while (true) {
        cv::Mat canvas = state.base_image.clone();
        for (size_t i = 0; i < state.points.size(); ++i) {
            cv::circle(canvas, state.points[i], 5, cv::Scalar(0, 255, 255), -1);
            cv::putText(canvas, std::to_string(i + 1), state.points[i] + cv::Point(6, -6),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 2);
            if (i > 0) {
                cv::line(canvas, state.points[i - 1], state.points[i], cv::Scalar(255, 128, 0), 2);
            }
        }
        if (state.points.size() == 4) {
            cv::line(canvas, state.points.back(), state.points.front(), cv::Scalar(255, 128, 0), 2);
        }
        cv::putText(canvas, "L-click: add 4 pts, R-click: undo, r: reset, Enter: confirm, Esc: skip",
                    cv::Point(12, 26), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
        cv::imshow(window_name, canvas);

        const int key = cv::waitKey(20) & 0xff;
        if (key == 27) {
            break;
        }
        if (key == 'r' || key == 'R') {
            state.points.clear();
            continue;
        }
        if ((key == 13 || key == 10) && state.points.size() == 4) {
            confirmed = true;
            break;
        }
    }

    cv::setMouseCallback(window_name, nullptr);
    cv::destroyWindow(window_name);
    g_roi_selection_state = nullptr;

    if (!confirmed) {
        return false;
    }
    state.points = orderPolygonClockwise(state.points);
    out_norm_poly = normalizePolygonPoints(state.points, preview.size());
    return out_norm_poly.size() == 4;
}

bool maybeSelectFrontSeatRoiOnce(bool& pending_selection,
                                 PersonPipeline& pipeline,
                                 const std::string& roi_file,
                                 const cv::Mat& preview) {
    if (!pending_selection) {
        return true;
    }
    pending_selection = false;

    FrontSeatRoiSelection selection;
    if (!selectFrontSeatRoiBoxes(preview, selection)) {
        std::cout << "[front-seat-roi] selection skipped" << std::endl;
        return true;
    }

    applyFrontSeatRoiSelection(pipeline, selection);
    pipeline.resetTemporalState();
    logFrontSeatRoiSelection(selection, "selected");
    if (!saveFrontSeatRoiFile(roi_file, selection)) {
        std::cerr << "[front-seat-roi] failed to save file: " << roi_file << std::endl;
    } else if (!roi_file.empty()) {
        std::cout << "[front-seat-roi] saved_file=" << roi_file << std::endl;
    }
    return true;
}

bool maybeSelectDashboardRoiOnce(bool& pending_selection,
                                 PersonPipeline& pipeline,
                                 UiStateManager& ui_state_mgr,
                                 const cv::Mat& bgr_input,
                                 const cv::Mat& depth_input,
                                 const cv::Mat& ir_raw_input,
                                 std::vector<PersonResult>& results,
                                 cv::Mat& vis) {
    if (!pending_selection) {
        return true;
    }

    cv::Mat show = vis.empty() ? bgr_input : vis;
    std::vector<cv::Point2f> norm_poly;
    pending_selection = false;
    if (!selectDashboardRoiPolygon(show, norm_poly)) {
        std::cout << "[dashboard-roi] selection skipped" << std::endl;
        return true;
    }

    pipeline.setDashboardRoiPolygonNorm(norm_poly);
    pipeline.resetTemporalState();
    ui_state_mgr.reset();
    std::cout << "[dashboard-roi] selected_norm=" << formatNormalizedPolygon(norm_poly) << std::endl;
    std::cout << "[dashboard-roi] export DMS_ONNX_DASHBOARD_ROI_QUAD="
              << formatNormalizedPolygon(norm_poly) << std::endl;

    results.clear();
    vis.release();
    try {
        if (!pipeline.run(bgr_input, depth_input, ir_raw_input, results)) {
            std::cerr << "pipeline rerun failed after dashboard ROI selection" << std::endl;
            return false;
        }
        PipelineVisualizer::draw(results, bgr_input, vis);
    } catch (const std::exception& e) {
        std::cerr << "pipeline rerun exception after dashboard ROI selection: " << e.what() << std::endl;
        return false;
    }
    return true;
}

void printFrameSummary(int frame_idx, const std::vector<PersonResult>& results) {
    int foot_cnt = 0;
    int head_cnt = 0;
    for (const auto& r : results) {
        if (r.foot_on_dashboard) ++foot_cnt;
        if (r.head_near_dashboard) ++head_cnt;
    }
    std::cout << "[frame " << frame_idx << "] targets=" << results.size()
              << " foot_dashboard=" << foot_cnt
              << " head_near_dashboard=" << head_cnt
              << std::endl;
}

bool selectPreferredHeight(const PersonResult& r,
                           float& out_height_mm,
                           float& out_conf,
                           const char*& out_src);
std::string mapBabyseatDirForDisplay(const std::string& label);
std::string formatJointDistances(const std::vector<JointDistance>& values);

void printResultDetails(const std::vector<PersonResult>& results) {
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        auto fmt_shoulder = [](float v) {
            if (v > 0 && std::isfinite(v)) {
                return cv::format("%.2f", v);
            } else {
                return std::string("N/A");
            }
        };
        auto fmt_height = [](float v) {
            if (v > 0 && std::isfinite(v)) {
                return cv::format("%.1f", v);
            } else {
                return std::string("N/A");
            }
        };
        float best_height_mm = -1.f;
        float best_height_conf = 0.f;
        const char* best_height_src = "none";
        const std::string face_bbox_str = r.has_face
            ? cv::format("(%d,%d,%d,%d)", r.face_bbox.x, r.face_bbox.y, r.face_bbox.width, r.face_bbox.height)
            : std::string("N/A");
        const std::string face_score_str = r.has_face
            ? cv::format("%.2f", r.face_score)
            : std::string("N/A");
        (void)selectPreferredHeight(r, best_height_mm, best_height_conf, best_height_src);
        std::cout << "#" << i
                  << " type=" << (r.det_label.empty() ? std::to_string(r.det.cls) : r.det_label)
                  << " seat=" << (r.seat_region.empty() ? "unknown" : r.seat_region)
                  << " bbox=" << r.det.bbox
                  << " belt=" << (r.belt_label.empty() ? "n/a" : r.belt_label)
                  << " prob=" << r.belt_prob
                  << " age=" << (r.age_label.empty() ? "n/a" : r.age_label)
                  << " age_prob=" << r.age_prob
                  << " gender=" << (r.gender_label.empty() ? "n/a" : r.gender_label)
                  << " gender_prob=" << r.gender_prob
                  << " babyseat_dir=" << (r.babyseat_dir_label.empty() ? "n/a" : mapBabyseatDirForDisplay(r.babyseat_dir_label))
                  << " babyseat_dir_prob=" << r.babyseat_dir_prob
                  << " kps2d=" << r.kps2d.size()
                  << " face=" << (r.has_face ? "Y" : "N")
                  << " face_bbox=" << face_bbox_str
                  << " face_score=" << face_score_str
                  << " bbox_only=" << (r.bbox_only ? "Y" : "N")
                  << " shoulder(meas)_mm=" << fmt_shoulder(r.shoulder_dist_mm)
                  << " shoulder(est)_mm=" << fmt_shoulder(r.shoulder_dist_mm_est)
                  << " height(best)_mm=" << fmt_height(best_height_mm)
                  << " src=" << best_height_src
                  << " conf_best=" << cv::format("%.2f", best_height_conf)
                  << " height(meas)_mm=" << fmt_height(r.height_mm)
                  << " height(meas)_raw_mm=" << fmt_height(r.height_mm_unclamped)
                  << " conf=" << cv::format("%.2f", r.height_conf)
                  << " height(est)_mm=" << fmt_height(r.height_mm_est)
                  << " height(est)_raw_mm=" << fmt_height(r.height_mm_est_unclamped)
                  << " conf_est=" << cv::format("%.2f", r.height_conf_est)
                  << " bodytype=" << (r.bodytype_label.empty() ? "n/a" : r.bodytype_label)
                  << " bodytype_conf=" << cv::format("%.2f", r.bodytype_conf)
                  << " bodytype_src=" << (r.bodytype_src.empty() ? "none" : r.bodytype_src)
                  << " bodytype_features=" << r.bodytype_valid_features
                  << " edges(meas)=[" << formatJointDistances(r.upper_body_adj_dist_mm) << "]"
                  << " edges(est)=[" << formatJointDistances(r.upper_body_adj_dist_mm_est) << "]"
                  << " foot_dashboard=" << (r.foot_on_dashboard ? "Y" : "N")
                  << "(" << cv::format("%.2f", r.foot_on_dashboard_score) << ")"
                  << " head_near_dashboard=" << (r.head_near_dashboard ? "Y" : "N")
                  << "(" << cv::format("%.2f", r.head_near_dashboard_score) << ")"
                  << " track=" << r.behavior_track_id;
        std::cout << std::endl;
        if (!r.babyseat_dir_label.empty()) {
            std::cout << "[babyseat-dir] seat="
                      << (r.seat_region.empty() ? "unknown" : r.seat_region)
                      << " dir=" << mapBabyseatDirForDisplay(r.babyseat_dir_label)
                      << " prob=" << cv::format("%.2f", r.babyseat_dir_prob)
                      << " bbox=" << r.det.bbox
                      << std::endl;
        }
    }
}


bool isValidMm(float v) {
    return std::isfinite(v) && v > 1e-3f;
}

bool selectPreferredHeight(const PersonResult& r,
                           float& out_height_mm,
                           float& out_conf,
                           const char*& out_src) {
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

std::string mapBabyseatDirForDisplay(const std::string& label) {
    std::string key;
    key.reserve(label.size());
    for (unsigned char ch : label) {
        if (std::isalnum(ch)) {
            key.push_back(static_cast<char>(std::tolower(ch)));
        }
    }
    if (key == "forward") return "前向";
    if (key == "back" || key == "backward" || key == "rearward") return "后向";
    return label;
}

std::string jointNameCn(int idx) {
    switch (idx) {
        case 0: return "鼻子";
        case 1: return "左眼";
        case 2: return "右眼";
        case 3: return "左耳";
        case 4: return "右耳";
        case 5: return "左肩";
        case 6: return "右肩";
        case 7: return "左肘";
        case 8: return "右肘";
        case 9: return "左腕";
        case 10: return "右腕";
        case 11: return "左髋";
        case 12: return "右髋";
        case 13: return "左膝";
        case 14: return "右膝";
        case 15: return "左踝";
        case 16: return "右踝";
        default: return "关节" + std::to_string(idx);
    }
}

std::string formatJointDistances(const std::vector<JointDistance>& edges) {
    if (edges.empty()) return "none";
    std::string out;
    out.reserve(edges.size() * 28);
    bool first = true;
    for (const auto& e : edges) {
        if (!first) out += ",";
        first = false;
        const std::string a_name = jointNameCn(e.joint_a);
        const std::string b_name = jointNameCn(e.joint_b);
        if (e.valid && isValidMm(e.dist_mm)) {
            out += cv::format("%s-%s:%.1f", a_name.c_str(), b_name.c_str(), e.dist_mm);
        } else {
            out += a_name + "-" + b_name + ":N/A";
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    CliOptions cli;
    if (!parseCli(argc, argv, cli)) {
        return 1;
    }
    if (cli.show_help) {
        printUsage(argv[0]);
        return 0;
    }

    PersonPipeline::Config cfg;
    cfg.det_onnx = cli.det_model;
    cfg.belt_onnx = cli.belt_model;
    cfg.pose_onnx = cli.pose_model;
    cfg.det_labels = cli.det_labels;
    cfg.det_person_cls = cli.det_person_cls;
    cfg.belt_labels = cli.belt_labels;
    cfg.babyseat_dir_onnx = cli.babyseat_dir_model;
    cfg.babyseat_dir_labels = cli.babyseat_dir_labels;
    cfg.age_onnx = cli.age_model;
    cfg.gender_onnx = cli.gender_model;
    cfg.age_labels = cli.age_labels;
    cfg.gender_labels = cli.gender_labels;
    cfg.cls_crop_expand_ratio = cli.cls_crop_expand_ratio;
    cfg.age_gender_crop_expand_ratio = cli.age_gender_crop_expand_ratio;
    cfg.age_score_threshold = cli.age_score_threshold;
    cfg.gender_score_threshold = cli.gender_score_threshold;
    cfg.face_model = cli.face_model;
    cfg.mono_model = cli.mono_model;
    cfg.mono_depth_model = cli.mono_depth_model;
    cfg.mono_calib_path = cli.mono_calib;
    cfg.bodytype_model_path = cli.bodytype_model_path;
    cfg.save_debug_dir = cli.save_debug_images_dir;
    if (!cli.camera_param_file.empty()) {
        std::string camera_error;
        if (!loadCameraParamFromTextFile(cli.camera_param_file, cli.camera_param_profile, cfg.cam, &camera_error)) {
            std::cerr << "failed to load --camera-param-file " << cli.camera_param_file
                      << " profile=" << cli.camera_param_profile
                      << ": " << camera_error << std::endl;
            return 1;
        }
        std::cout << "[camera] file=" << cli.camera_param_file
                  << " profile=" << cli.camera_param_profile
                  << " " << cameraParamSummary(cfg.cam) << std::endl;
    } else {
        std::cout << "[camera] default " << cameraParamSummary(cfg.cam) << std::endl;
    }
    if (!cli.mono_model.empty()) {
        cfg.mono_is_rknn = (cli.mono_model.find(".rknn") != std::string::npos);
    }

    PersonPipeline pipeline(cfg);
    if (!pipeline.load()) {
        std::cerr << "Load config failed" << std::endl;
        return 1;
    }
    BodyTypeStartupCalibration bodytype_calib;
    bodytype_calib.enabled = cli.bodytype_calib_driver;
    bodytype_calib.anchor_seat = cli.bodytype_calib_seat;
    bodytype_calib.required_samples = std::max(1, cli.bodytype_calib_samples);
    bodytype_calib.output_file = cli.bodytype_calib_file;
    bodytype_calib.base_model = pipeline.bodyTypeModel();
    if (bodytype_calib.enabled) {
        std::cout << "[bodytype-calib] enabled seat=" << bodytype_calib.anchor_seat
                  << " samples=" << bodytype_calib.required_samples
                  << " output_file=" << bodytype_calib.output_file << std::endl;
    }
    FrontSeatRoiSelection loaded_front_seat_roi;
    if (loadFrontSeatRoiFile(cli.front_seat_roi_file, loaded_front_seat_roi)) {
        applyFrontSeatRoiSelection(pipeline, loaded_front_seat_roi);
        logFrontSeatRoiSelection(loaded_front_seat_roi, "file");
        if (!cli.front_seat_roi_file.empty()) {
            std::cout << "[front-seat-roi] file=" << cli.front_seat_roi_file << std::endl;
        }
    }
    UiStateManager ui_state_mgr;
    if (!cli.ui_state_file.empty()) {
        std::cout << "[ui] state_file=" << cli.ui_state_file << std::endl;
        if (!ui_state_mgr.writeStateFile(cli.ui_state_file, -1, {})) {
            std::cerr << "[ui] initial state file write failed" << std::endl;
        }
    }

    cv::Mat static_depth;
    if (!cli.depth_path.empty()) {
        cv::Mat depth_raw = cv::imread(cli.depth_path, cv::IMREAD_UNCHANGED);
        if (depth_raw.empty()) {
            std::cerr << "failed to read depth image: " << cli.depth_path << std::endl;
            return 1;
        }
        std::string depth_rule;
        if (!prepareDepthU16(depth_raw, static_depth, &depth_rule) || static_depth.empty()) {
            std::cerr << "failed to prepare depth image as 16UC1: " << cli.depth_path << std::endl;
            return 1;
        }
        std::cout << "[depth] image raw=" << depth_raw.cols << "x" << depth_raw.rows << " "
                  << cvTypeString(depth_raw)
                  << " -> depth=" << static_depth.cols << "x" << static_depth.rows << " "
                  << cvTypeString(static_depth)
                  << " rule=" << depth_rule << std::endl;
    }

    std::cout << "[input] mode=" << modeName(cli.mode);
    if (cli.mode == InputMode::Image) std::cout << " path=" << cli.image_path;
    if (cli.mode == InputMode::Video) std::cout << " path=" << cli.video_path;
    if (cli.mode == InputMode::Camera) std::cout << " id=" << cli.camera_id;
    if (cli.mode == InputMode::IRDir) std::cout << " ir_dir=" << cli.ir_dir_path;
    std::cout << std::endl;
    bool pending_front_seat_roi_selection = cli.select_front_seat_roi;
    bool pending_dashboard_roi_selection = cli.select_dashboard_roi;

    if (cli.mode == InputMode::Image) {
        cv::Mat image = cv::imread(cli.image_path, cv::IMREAD_UNCHANGED);
        if (image.empty()) {
            std::cerr << "failed to read image: " << cli.image_path << std::endl;
            return 1;
        }
        cv::Mat bgr_input;
        cv::Mat ir_raw_input;
        std::string input_rule;
        if (!prepareBgrAndIr(image, bgr_input, ir_raw_input, &input_rule)) {
            std::cerr << "failed to prepare bgr/ir inputs from image: " << cli.image_path << std::endl;
            return 1;
        }
        printInputFormatInfo("image", image, bgr_input, ir_raw_input, input_rule);

        std::vector<PersonResult> results;
        cv::Mat vis;
        if (!maybeSelectFrontSeatRoiOnce(pending_front_seat_roi_selection,
                                         pipeline,
                                         cli.front_seat_roi_file,
                                         bgr_input)) {
            return 1;
        }
        if (!promptBodyTypeStartupCalibration(bodytype_calib, bgr_input, !cli.no_display)) {
            return 1;
        }
        try {
            if (!pipeline.run(bgr_input, static_depth, ir_raw_input, results)) {
                std::cerr << "pipeline run failed" << std::endl;
                return 1;
            }
            PipelineVisualizer::draw(results, bgr_input, vis);
        } catch (const std::exception& e) {
            std::cerr << "pipeline exception: " << e.what() << std::endl;
            return 1;
        }
        if (!maybeSelectDashboardRoiOnce(pending_dashboard_roi_selection, pipeline,
                                         ui_state_mgr,
                                         bgr_input, static_depth, ir_raw_input, results, vis)) {
            return 1;
        }
        if (!updateBodyTypeStartupCalibration(bodytype_calib, pipeline, results)) {
            return 1;
        }
        if (!ui_state_mgr.writeStateFile(cli.ui_state_file, 0, results)) {
            std::cerr << "[ui] state file update failed" << std::endl;
        }

        std::cout << "Targets: " << results.size() << std::endl;
        printResultDetails(results);

        if (!vis.empty()) {
            cv::imwrite("pipeline_out.jpg", vis);
        }
        return 0;
    }

    if (cli.mode == InputMode::IRDir) {
        std::vector<std::filesystem::path> ir_files;
        if (!collectImageFiles(cli.ir_dir_path, ir_files)) {
            return 1;
        }
        std::vector<std::filesystem::path> depth_files;
        if (!buildDepthFilePairs(ir_files, cli.depth_dir_path, depth_files)) {
            return 1;
        }
        std::cout << "[ir-dir] frames=" << ir_files.size();
        if (!cli.depth_dir_path.empty()) std::cout << " depth_frames=" << depth_files.size();
        std::cout << std::endl;

        cv::VideoWriter writer;
        const double seq_fps = 25.0;
        int frame_idx = 0;
        for (size_t i = 0; i < ir_files.size(); ++i) {
            cv::Mat ir_input = cv::imread(ir_files[i].string(), cv::IMREAD_UNCHANGED);
            if (ir_input.empty()) {
                std::cerr << "failed to read ir frame: " << ir_files[i] << std::endl;
                ++frame_idx;
                continue;
            }

            cv::Mat bgr_input;
            cv::Mat ir_raw_input;
            std::string input_rule;
            if (!prepareBgrAndIr(ir_input, bgr_input, ir_raw_input, &input_rule)) {
                std::cerr << "failed to prepare bgr/ir at frame " << frame_idx << std::endl;
                ++frame_idx;
                continue;
            }
            if (frame_idx == 0) {
                printInputFormatInfo("ir-dir-first-frame", ir_input, bgr_input, ir_raw_input, input_rule);
            }

            cv::Mat depth_input;
            if (!depth_files.empty() && !depth_files[i].empty()) {
                cv::Mat depth_raw = cv::imread(depth_files[i].string(), cv::IMREAD_UNCHANGED);
                if (depth_raw.empty()) {
                    std::cerr << "failed to read depth frame: " << depth_files[i] << std::endl;
                    ++frame_idx;
                    continue;
                }
                std::string depth_rule;
                if (!prepareDepthU16(depth_raw, depth_input, &depth_rule) || depth_input.empty()) {
                    std::cerr << "failed to prepare depth frame at frame " << frame_idx << std::endl;
                    ++frame_idx;
                    continue;
                }
                if (frame_idx == 0) {
                    std::cout << "[depth-dir] first-frame raw="
                              << depth_raw.cols << "x" << depth_raw.rows << " " << cvTypeString(depth_raw)
                              << " -> depth="
                              << depth_input.cols << "x" << depth_input.rows << " " << cvTypeString(depth_input)
                              << " rule=" << depth_rule
                              << std::endl;
                }
            }

            if (!depth_input.empty() && depth_input.size() != bgr_input.size()) {
                cv::Mat depth_resized;
                cv::resize(depth_input, depth_resized, bgr_input.size(), 0, 0, cv::INTER_NEAREST);
                depth_input = depth_resized;
                if (frame_idx == 0) {
                    std::cout << "[depth] resized to match rgb: "
                              << depth_input.cols << "x" << depth_input.rows << std::endl;
                }
            }

            std::vector<PersonResult> results;
            cv::Mat vis;
            bool ok = false;
            if (!maybeSelectFrontSeatRoiOnce(pending_front_seat_roi_selection,
                                             pipeline,
                                             cli.front_seat_roi_file,
                                             bgr_input)) {
                return 1;
            }
            if (!promptBodyTypeStartupCalibration(bodytype_calib, bgr_input, !cli.no_display)) {
                return 1;
            }
            try {
                ok = pipeline.run(bgr_input, depth_input, ir_raw_input, results);
                if (ok) PipelineVisualizer::draw(results, bgr_input, vis);
            } catch (const std::exception& e) {
                std::cerr << "pipeline exception at frame " << frame_idx << ": " << e.what() << std::endl;
            }
            if (!ok) {
                std::cerr << "pipeline run failed at frame " << frame_idx << std::endl;
                ++frame_idx;
                continue;
            }
            if (!maybeSelectDashboardRoiOnce(pending_dashboard_roi_selection, pipeline,
                                             ui_state_mgr,
                                             bgr_input, depth_input, ir_raw_input, results, vis)) {
                return 1;
            }
            if (!updateBodyTypeStartupCalibration(bodytype_calib, pipeline, results)) {
                return 1;
            }
            if (!ui_state_mgr.writeStateFile(cli.ui_state_file, frame_idx, results)) {
                std::cerr << "[ui] state file update failed at frame " << frame_idx << std::endl;
            }

            printFrameSummary(frame_idx, results);
            printResultDetails(results);
            cv::Mat show = vis.empty() ? bgr_input : vis;

            if (!cli.save_video_path.empty()) {
                if (!writer.isOpened()) {
                    int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
                    if (!writer.open(cli.save_video_path, fourcc, seq_fps, show.size())) {
                        std::cerr << "failed to open output video: " << cli.save_video_path << std::endl;
                        return 1;
                    }
                }
                writer.write(show);
            }

            if (!cli.no_display) {
                cv::imshow("person_pipeline", show);
                int key = cv::waitKey(1) & 0xff;
                if (key == 'q' || key == 27) {
                    break;
                }
            }

            ++frame_idx;
            if (cli.max_frames > 0 && frame_idx >= cli.max_frames) {
                break;
            }
        }

        if (!cli.no_display) {
            cv::destroyAllWindows();
        }
        return 0;
    }

    cv::VideoCapture cap;
    if (cli.mode == InputMode::Video) {
        cap.open(cli.video_path);
    } else {
        if (!openCameraV4L2(cli.camera_id, cli.camera_fps, cap)) {
            std::cerr << "failed to open input source via V4L2 camera_id=" << cli.camera_id << std::endl;
            return 1;
        }
        std::cout << "[input] camera backend=v4l2 requested_fps=" << cli.camera_fps
                  << " actual="
                  << static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH)) << "x"
                  << static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT))
                  << " fps=" << cap.get(cv::CAP_PROP_FPS)
                  << " buffer=" << cap.get(cv::CAP_PROP_BUFFERSIZE)
                  << std::endl;
    }
    if (!cap.isOpened()) {
        std::cerr << "failed to open input source" << std::endl;
        return 1;
    }

    cv::VideoCapture depth_cap;
    const bool use_depth_video = !cli.depth_video_path.empty();
    if (use_depth_video) {
        if (!depth_cap.open(cli.depth_video_path)) {
            std::cerr << "failed to open depth video: " << cli.depth_video_path << std::endl;
            return 1;
        }
    }

    double input_fps = cap.get(cv::CAP_PROP_FPS);
    if (input_fps <= 1.0 || !std::isfinite(input_fps)) {
        input_fps = 25.0;
    }
    cv::VideoWriter writer;
    int frame_idx = 0;
    std::ofstream observations;
    if (const char* output = std::getenv("DMS_BATCH_UI_JSONL")) {
        observations.open(output);
        if (!observations) {
            std::cerr << "Cannot open batch observations" << std::endl;
            return 1;
        }
    }
    enum class FrameProcessAction {
        Continue,
        Stop,
        Fatal,
    };
    double last_process_ms = 0.0;
    auto process_frame = [&](const cv::Mat& frame, cv::Mat depth_input) -> FrameProcessAction {
        const auto t_process_start = std::chrono::steady_clock::now();

        cv::Mat bgr_input;
        cv::Mat ir_raw_input;
        std::string input_rule;
        if (!prepareBgrAndIr(frame, bgr_input, ir_raw_input, &input_rule)) {
            std::cerr << "failed to prepare bgr/ir inputs at frame " << frame_idx << std::endl;
            ++frame_idx;
            last_process_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_process_start).count();
            return FrameProcessAction::Continue;
        }
        if (frame_idx == 0) {
            std::string source_tag = (cli.mode == InputMode::Video) ? "video-first-frame" : "camera-first-frame";
            printInputFormatInfo(source_tag, frame, bgr_input, ir_raw_input, input_rule);
        }

        if (!depth_input.empty() && depth_input.size() != bgr_input.size()) {
            cv::Mat depth_resized;
            cv::resize(depth_input, depth_resized, bgr_input.size(), 0, 0, cv::INTER_NEAREST);
            depth_input = depth_resized;
            if (frame_idx == 0) {
                std::cout << "[depth] resized to match rgb: "
                          << depth_input.cols << "x" << depth_input.rows << std::endl;
            }
        }

        std::vector<PersonResult> results;
        cv::Mat vis;
        bool ok = false;
        if (!maybeSelectFrontSeatRoiOnce(pending_front_seat_roi_selection,
                                         pipeline,
                                         cli.front_seat_roi_file,
                                         bgr_input)) {
            last_process_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_process_start).count();
            return FrameProcessAction::Fatal;
        }
        if (!promptBodyTypeStartupCalibration(bodytype_calib, bgr_input, !cli.no_display)) {
            last_process_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_process_start).count();
            return FrameProcessAction::Fatal;
        }
        try {
            ok = pipeline.run(bgr_input, depth_input, ir_raw_input, results);
            if (ok) PipelineVisualizer::draw(results, bgr_input, vis);
        } catch (const std::exception& e) {
            std::cerr << "pipeline exception at frame " << frame_idx << ": " << e.what() << std::endl;
        }
        if (!ok) {
            std::cerr << "pipeline run failed at frame " << frame_idx << std::endl;
            ++frame_idx;
            last_process_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_process_start).count();
            return FrameProcessAction::Continue;
        }
        if (!maybeSelectDashboardRoiOnce(pending_dashboard_roi_selection, pipeline,
                                         ui_state_mgr,
                                         bgr_input, depth_input, ir_raw_input, results, vis)) {
            last_process_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_process_start).count();
            return FrameProcessAction::Fatal;
        }
        if (!updateBodyTypeStartupCalibration(bodytype_calib, pipeline, results)) {
            last_process_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_process_start).count();
            return FrameProcessAction::Fatal;
        }
        if (!ui_state_mgr.writeStateFile(cli.ui_state_file, frame_idx, results)) {
            std::cerr << "[ui] state file update failed at frame " << frame_idx << std::endl;
            if (observations.is_open()) return FrameProcessAction::Fatal;
        }

        if (observations.is_open()) {
            const auto elapsed = std::chrono::steady_clock::now() - t_process_start;
            // Export exactly the smoothed state used by the display, without updating it twice.
            std::ifstream state(cli.ui_state_file);
            if (!state) return FrameProcessAction::Fatal;
            observations << "{\"processing_ms\":"
                         << std::chrono::duration<double, std::milli>(elapsed).count()
                         << ",\"ui_state\":";
            std::string line;
            while (std::getline(state, line)) observations << line;
            observations << "}\n";
            if (state.bad() || !observations) return FrameProcessAction::Fatal;
        }
        printFrameSummary(frame_idx, results);
        printResultDetails(results);
        cv::Mat show = vis.empty() ? bgr_input : vis;
        if (const char* packet_path = std::getenv("DMS_LIVE_PACKET")) {
            const double processing_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_process_start).count();
            if (!publish_live_frame(packet_path, frame_idx, input_fps,
                    cap.get(cv::CAP_PROP_FRAME_COUNT), processing_ms,
                    show(cv::Rect(0, 0, bgr_input.cols, bgr_input.rows)), cli.ui_state_file)) {
                std::cerr << "[live] failed to publish frame " << frame_idx << std::endl;
                return FrameProcessAction::Fatal;
            }
        }

        if (!cli.save_video_path.empty()) {
            if (!writer.isOpened()) {
                int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
                if (!writer.open(cli.save_video_path, fourcc, input_fps, show.size())) {
                    std::cerr << "failed to open output video: " << cli.save_video_path << std::endl;
                    last_process_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - t_process_start).count();
                    return FrameProcessAction::Fatal;
                }
            }
            writer.write(show);
        }

        bool stop_requested = false;
        if (!cli.no_display) {
            cv::imshow("person_pipeline", show);
            int key = cv::waitKey(1) & 0xff;
            if (key == 'q' || key == 27) {
                stop_requested = true;
            }
        }

        ++frame_idx;
        if (cli.max_frames > 0 && frame_idx >= cli.max_frames) {
            stop_requested = true;
        }

        last_process_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t_process_start).count();
        return stop_requested ? FrameProcessAction::Stop : FrameProcessAction::Continue;
    };

    // Browser MJPEG is live input too. Drop old frames instead of accumulating latency.
    const bool live_video = cli.mode == InputMode::Video && std::getenv("DMS_LIVE_VIDEO_LATEST") != nullptr;
    const bool use_latest_camera_mode = (cli.mode == InputMode::Camera || live_video) && !use_depth_video;
    if (use_latest_camera_mode) {
        std::cout << "[input] camera mode=latest-frame drop-old=1" << std::endl;
        LatestFrameBuffer latest;
        std::atomic<bool> stop_capture{false};
        std::thread capture_thread([&]() {
            while (!stop_capture.load()) {
                cv::Mat frame;
                if (!cap.read(frame) || frame.empty()) {
                    break;
                }
                {
                    std::lock_guard<std::mutex> lk(latest.mu);
                    if (!latest.latest_frame.empty() && latest.published_id > latest.consumed_id) {
                        ++latest.dropped_frames;
                    }
                    latest.latest_frame = std::move(frame);
                    ++latest.published_id;
                    ++latest.captured_frames;
                }
                latest.cv.notify_one();
            }
            {
                std::lock_guard<std::mutex> lk(latest.mu);
                latest.closed = true;
            }
            latest.cv.notify_all();
        });

        bool fatal_error = false;
        unsigned long long last_seen_frame_id = 0;
        unsigned long long processed_frames = 0;
        unsigned long long prev_captured = 0;
        unsigned long long prev_processed = 0;
        unsigned long long prev_dropped = 0;
        auto perf_window_start = std::chrono::steady_clock::now();

        while (true) {
            cv::Mat frame;
            {
                std::unique_lock<std::mutex> lk(latest.mu);
                latest.cv.wait(lk, [&]() {
                    return latest.closed || latest.published_id != last_seen_frame_id;
                });
                if (latest.closed && latest.published_id == last_seen_frame_id) {
                    break;
                }
                frame = latest.latest_frame.clone();
                last_seen_frame_id = latest.published_id;
                latest.consumed_id = latest.published_id;
            }
            if (frame.empty()) {
                continue;
            }

            cv::Mat depth_input;
            if (!static_depth.empty()) {
                depth_input = static_depth;
            }
            FrameProcessAction action = process_frame(frame, depth_input);
            ++processed_frames;

            const auto now = std::chrono::steady_clock::now();
            const double perf_window_s =
                std::chrono::duration<double>(now - perf_window_start).count();
            if (perf_window_s >= 1.0) {
                unsigned long long captured_total = 0;
                unsigned long long dropped_total = 0;
                {
                    std::lock_guard<std::mutex> lk(latest.mu);
                    captured_total = latest.captured_frames;
                    dropped_total = latest.dropped_frames;
                }
                const double capture_fps = static_cast<double>(captured_total - prev_captured) / perf_window_s;
                const double proc_fps = static_cast<double>(processed_frames - prev_processed) / perf_window_s;
                const double drop_fps = static_cast<double>(dropped_total - prev_dropped) / perf_window_s;
                std::cout << "[perf] capture_fps=" << cv::format("%.2f", capture_fps)
                          << " proc_fps=" << cv::format("%.2f", proc_fps)
                          << " drop_fps=" << cv::format("%.2f", drop_fps)
                          << " dropped_total=" << dropped_total
                          << " frame_ms=" << cv::format("%.2f", last_process_ms)
                          << std::endl;
                prev_captured = captured_total;
                prev_processed = processed_frames;
                prev_dropped = dropped_total;
                perf_window_start = now;
            }

            if (action == FrameProcessAction::Fatal) {
                fatal_error = true;
                break;
            }
            if (action == FrameProcessAction::Stop) {
                break;
            }
        }

        stop_capture = true;
        {
            std::lock_guard<std::mutex> lk(latest.mu);
            latest.closed = true;
        }
        latest.cv.notify_all();
        if (capture_thread.joinable()) {
            capture_thread.join();
        }
        if (fatal_error) {
            if (!cli.no_display) {
                cv::destroyAllWindows();
            }
            return 1;
        }
    } else {
        while (true) {
            cv::Mat frame;
            if (!cap.read(frame) || frame.empty()) {
                break;
            }

            cv::Mat depth_input;
            if (use_depth_video) {
                cv::Mat depth_frame_raw;
                if (!depth_cap.read(depth_frame_raw) || depth_frame_raw.empty()) {
                    std::cerr << "depth video ended or read failed at frame " << frame_idx << std::endl;
                    break;
                }
                std::string depth_rule;
                if (!prepareDepthU16(depth_frame_raw, depth_input, &depth_rule) || depth_input.empty()) {
                    std::cerr << "failed to prepare depth frame at frame " << frame_idx << std::endl;
                    ++frame_idx;
                    continue;
                }
                if (frame_idx == 0) {
                    std::cout << "[depth-video] first-frame raw="
                              << depth_frame_raw.cols << "x" << depth_frame_raw.rows << " "
                              << cvTypeString(depth_frame_raw)
                              << " -> depth=" << depth_input.cols << "x" << depth_input.rows << " "
                              << cvTypeString(depth_input)
                              << " rule=" << depth_rule
                              << std::endl;
                }
            } else if (!static_depth.empty()) {
                depth_input = static_depth;
            }

            FrameProcessAction action = process_frame(frame, depth_input);
            if (action == FrameProcessAction::Fatal) {
                if (!cli.no_display) {
                    cv::destroyAllWindows();
                }
                return 1;
            }
            if (action == FrameProcessAction::Stop) {
                break;
            }
        }
    }

    if (!cli.no_display) {
        cv::destroyAllWindows();
    }

    return 0;
}
