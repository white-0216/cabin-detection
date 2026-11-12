#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "infer_lite_mono_onnx.h"
#include "mono_calib.h"
/*
./build_onnx/pipeline/lite_mono_calib_app \
  --onnx models/lite-mono/lite_mono_full_2.5m.onnx \
  --camera 0 \
  --camera-fps 15 \
  --input-size 384 384 \
  --save-calib modules/lite-mono/auto_calib_from_clicks.yaml


*/
namespace {

enum class InputMode {
    IRDir,
    Camera,
};

struct CliOptions {
    std::string onnx_path;
    InputMode mode{InputMode::IRDir};
    std::string ir_dir;
    int camera_id{0};
    float camera_fps{15.f};
    std::string save_calib_path{"modules/lite-mono/auto_calib_from_clicks.yaml"};
    cv::Size input_size{};
    float fps{5.f};
    bool assume_zero_shift{false};
    bool show_help{false};
};

struct PointDepthSample {
    cv::Point pixel;
    float pred_depth_m{0.f};
    float true_depth_m{0.f};
    std::string frame_name;
};

struct AppState {
    CliOptions cli;
    std::vector<std::filesystem::path> ir_files;
    size_t frame_idx{0};
    size_t live_frame_idx{0};
    bool paused{false};
    cv::VideoCapture cap;
    cv::Mat current_ir_u8;
    cv::Mat current_depth_m;
    std::string current_frame_name;
    std::optional<cv::Point> last_point;
    std::vector<PointDepthSample> samples;
};

void printUsage(const char* prog) {
    std::cout
        << "Usage:\n"
        << "  " << prog << " --onnx <lite_mono.onnx> --ir-dir <dir> --input-size <H> <W> [options]\n"
        << "  " << prog << " --onnx <lite_mono.onnx> --camera [camera_id] --input-size <H> <W> [options]\n"
        << "\nOptions:\n"
        << "  --save-calib <path>          Output YAML path, default modules/lite-mono/auto_calib_from_clicks.yaml\n"
        << "  --fps <f>                    Playback fps for --ir-dir, default 5\n"
        << "  --camera-fps <f>             Requested V4L2 camera fps, default 15\n"
        << "  --assume-zero-shift          Force shift=0; with one point sample this is implied\n"
        << "  --help                       Show this help\n"
        << "\nKeys:\n"
        << "  left click                   Pick one point, then input camera-to-point distance in terminal\n"
        << "  space                        Pause/resume playback\n"
        << "  n                            Next frame and pause\n"
        << "  u                            Undo last sample\n"
        << "  s                            Save current scale/shift YAML\n"
        << "  q                            Quit\n";
}

bool parseInt(const char* s, int& out) {
    try {
        size_t pos = 0;
        int v = std::stoi(s, &pos);
        if (pos != std::string(s).size()) return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

bool parseFloat(const char* s, float& out) {
    try {
        size_t pos = 0;
        float v = std::stof(s, &pos);
        if (pos != std::string(s).size()) return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

bool parseArgs(int argc, char** argv, CliOptions& opt) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--onnx") {
            if (i + 1 >= argc) return false;
            opt.onnx_path = argv[++i];
        } else if (arg == "--ir-dir") {
            opt.mode = InputMode::IRDir;
            if (i + 1 >= argc) return false;
            opt.ir_dir = argv[++i];
        } else if (arg == "--camera") {
            opt.mode = InputMode::Camera;
            if (i + 1 < argc) {
                std::string next = argv[i + 1];
                if (!next.empty() && next[0] != '-') {
                    if (!parseInt(argv[++i], opt.camera_id)) {
                        return false;
                    }
                }
            }
        } else if (arg == "--input-size") {
            if (i + 2 >= argc) return false;
            int h = 0;
            int w = 0;
            if (!parseInt(argv[++i], h) || !parseInt(argv[++i], w) || h <= 0 || w <= 0) {
                return false;
            }
            opt.input_size = cv::Size(w, h);
        } else if (arg == "--save-calib") {
            if (i + 1 >= argc) return false;
            opt.save_calib_path = argv[++i];
        } else if (arg == "--fps") {
            if (i + 1 >= argc) return false;
            if (!parseFloat(argv[++i], opt.fps) || opt.fps <= 0.f) {
                return false;
            }
        } else if (arg == "--camera-fps") {
            if (i + 1 >= argc) return false;
            if (!parseFloat(argv[++i], opt.camera_fps) || opt.camera_fps <= 0.f || opt.camera_fps > 120.f) {
                return false;
            }
        } else if (arg == "--assume-zero-shift") {
            opt.assume_zero_shift = true;
        } else if (arg == "--help" || arg == "-h") {
            opt.show_help = true;
            return true;
        } else {
            std::cerr << "unknown arg: " << arg << std::endl;
            return false;
        }
    }
    return true;
}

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

bool collectImageFiles(const std::string& dir_path,
                       std::vector<std::filesystem::path>& out_files) {
    out_files.clear();
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(dir_path, ec)) {
        return false;
    }
    static const std::vector<std::string> kExts{
        ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
    };
    for (const auto& entry : fs::directory_iterator(dir_path, ec)) {
        if (ec) return false;
        if (!entry.is_regular_file()) continue;
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char ch) {
            return static_cast<char>(std::tolower(ch));
        });
        if (std::find(kExts.begin(), kExts.end(), ext) != kExts.end()) {
            out_files.push_back(entry.path());
        }
    }
    std::sort(out_files.begin(), out_files.end());
    return !out_files.empty();
}

float percentileOfVector(std::vector<float> values, double q) {
    if (values.empty()) return 0.f;
    q = std::clamp(q, 0.0, 1.0);
    const size_t idx = static_cast<size_t>(q * static_cast<double>(values.size() - 1));
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(idx), values.end());
    return values[idx];
}

cv::Mat normalizeGrayForDisplay(const cv::Mat& gray_src) {
    cv::Mat gray;
    if (gray_src.channels() == 1) {
        gray = gray_src;
    } else {
        cv::cvtColor(gray_src, gray, cv::COLOR_BGR2GRAY);
    }

    cv::Mat gray_f;
    gray.convertTo(gray_f, CV_32F);
    std::vector<float> vals;
    vals.assign(gray_f.ptr<float>(), gray_f.ptr<float>() + gray_f.total());
    float lo = percentileOfVector(vals, 0.02);
    float hi = percentileOfVector(std::move(vals), 0.98);
    if (!std::isfinite(lo) || !std::isfinite(hi) || hi <= lo + 1e-6f) {
        double minv = 0.0;
        double maxv = 0.0;
        cv::minMaxLoc(gray_f, &minv, &maxv);
        lo = static_cast<float>(minv);
        hi = static_cast<float>(maxv);
    }
    if (hi <= lo + 1e-6f) hi = lo + 1.f;

    cv::Mat disp = (gray_f - lo) / (hi - lo);
    cv::min(disp, 1.0f, disp);
    cv::max(disp, 0.0f, disp);
    cv::Mat out_u8;
    disp.convertTo(out_u8, CV_8U, 255.0);
    return out_u8;
}

cv::Mat colorizeDepth(const cv::Mat& depth_m) {
    CV_Assert(depth_m.type() == CV_32F);
    std::vector<float> valid;
    valid.reserve(depth_m.total());
    for (int y = 0; y < depth_m.rows; ++y) {
        const float* row = depth_m.ptr<float>(y);
        for (int x = 0; x < depth_m.cols; ++x) {
            float v = row[x];
            if (std::isfinite(v) && v > 0.f) valid.push_back(v);
        }
    }
    float lo = 0.f;
    float hi = 1.f;
    if (!valid.empty()) {
        lo = *std::min_element(valid.begin(), valid.end());
        hi = percentileOfVector(std::move(valid), 0.95);
    }
    if (!std::isfinite(lo) || !std::isfinite(hi) || hi <= lo + 1e-6f) {
        double minv = 0.0;
        double maxv = 0.0;
        cv::minMaxLoc(depth_m, &minv, &maxv);
        lo = static_cast<float>(minv);
        hi = static_cast<float>(maxv);
    }
    if (hi <= lo + 1e-6f) hi = lo + 1.f;

    cv::Mat norm = (depth_m - lo) / (hi - lo);
    cv::min(norm, 1.0f, norm);
    cv::max(norm, 0.0f, norm);
    cv::Mat depth_u8;
    norm.convertTo(depth_u8, CV_8U, 255.0);
    cv::Mat color_bgr;
    cv::applyColorMap(depth_u8, color_bgr, cv::COLORMAP_MAGMA);
    return color_bgr;
}

bool loadCurrentFrame(AppState& state) {
    cv::Mat ir_raw;
    if (state.cli.mode == InputMode::Camera) {
        if (!state.cap.isOpened()) return false;
        if (!state.cap.read(ir_raw) || ir_raw.empty()) {
            std::cerr << "failed to read frame from camera_id=" << state.cli.camera_id << std::endl;
            return false;
        }
        state.current_frame_name = "camera#" + std::to_string(state.cli.camera_id) +
                                   " frame=" + std::to_string(state.live_frame_idx++);
    } else {
        if (state.ir_files.empty() || state.frame_idx >= state.ir_files.size()) return false;
        const auto& path = state.ir_files[state.frame_idx];
        ir_raw = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
        if (ir_raw.empty()) {
            std::cerr << "failed to read " << path << std::endl;
            return false;
        }
        state.current_frame_name = path.filename().string();
    }
    state.current_ir_u8 = normalizeGrayForDisplay(ir_raw);
    if (!infer_lite_mono_onnx(state.cli.onnx_path, ir_raw, state.cli.input_size, state.current_depth_m) ||
        state.current_depth_m.empty()) {
        std::cerr << "lite-mono infer failed for " << state.current_frame_name << std::endl;
        return false;
    }
    state.last_point.reset();
    return true;
}

bool parseMetricValue(const std::string& text, float& out_m) {
    std::string s;
    s.reserve(text.size());
    for (char ch : text) {
        if (!std::isspace(static_cast<unsigned char>(ch))) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (s.empty()) return false;

    auto try_suffix = [&](const std::string& suffix, float scale) -> bool {
        if (s.size() <= suffix.size()) return false;
        if (s.compare(s.size() - suffix.size(), suffix.size(), suffix) != 0) return false;
        try {
            const float v = std::stof(s.substr(0, s.size() - suffix.size()));
            out_m = v * scale;
            return std::isfinite(out_m) && out_m > 0.f;
        } catch (...) {
            return false;
        }
    };

    if (try_suffix("mm", 0.001f)) return true;
    if (try_suffix("cm", 0.01f)) return true;
    if (try_suffix("m", 1.0f)) return true;

    try {
        const float v = std::stof(s);
        out_m = (v > 20.f) ? (v * 0.001f) : v;
        return std::isfinite(out_m) && out_m > 0.f;
    } catch (...) {
        return false;
    }
}

bool solvePointDepth(const std::vector<PointDepthSample>& samples,
                     bool assume_zero_shift,
                     float& out_scale,
                     float& out_shift,
                     float& out_rmse) {
    out_scale = 1.f;
    out_shift = 0.f;
    out_rmse = 0.f;
    if (samples.empty()) return false;

    const bool force_zero_shift = assume_zero_shift || samples.size() == 1;
    double sum_pp = 0.0;
    double sum_pt = 0.0;
    double sum_p = 0.0;
    double sum_t = 0.0;
    double sum_tt = 0.0;
    for (const auto& s : samples) {
        const double p = s.pred_depth_m;
        const double t = s.true_depth_m;
        sum_pp += p * p;
        sum_pt += p * t;
        sum_p += p;
        sum_t += t;
        sum_tt += t * t;
    }

    if (force_zero_shift) {
        if (sum_pp <= 1e-12) return false;
        out_scale = static_cast<float>(sum_pt / sum_pp);
        out_shift = 0.f;
    } else {
        const double n = static_cast<double>(samples.size());
        const double det = sum_pp * n - sum_p * sum_p;
        if (std::fabs(det) < 1e-12) return false;
        out_scale = static_cast<float>((n * sum_pt - sum_p * sum_t) / det);
        out_shift = static_cast<float>((sum_pp * sum_t - sum_p * sum_pt) / det);
    }

    double rmse_acc = 0.0;
    for (const auto& s : samples) {
        const double err = static_cast<double>(out_scale) * s.pred_depth_m + static_cast<double>(out_shift) - s.true_depth_m;
        rmse_acc += err * err;
    }
    out_rmse = static_cast<float>(std::sqrt(rmse_acc / static_cast<double>(samples.size())));
    return std::isfinite(out_scale) && std::isfinite(out_shift) && std::isfinite(out_rmse);
}

std::string currentSolutionText(const AppState& state) {
    float scale = 1.f;
    float shift = 0.f;
    float rmse = 0.f;
    if (!solvePointDepth(state.samples, state.cli.assume_zero_shift, scale, shift, rmse)) {
        const int need = state.cli.assume_zero_shift ? 1 : 2;
        return "samples=" + std::to_string(state.samples.size()) + " need>=" + std::to_string(need);
    }
    return cv::format("samples=%zu scale=%.4f shift=%.4f rmse=%.4fm",
                      state.samples.size(), scale, shift, rmse);
}

bool saveCurrentSolution(const AppState& state) {
    float scale = 1.f;
    float shift = 0.f;
    float rmse = 0.f;
    if (!solvePointDepth(state.samples, state.cli.assume_zero_shift, scale, shift, rmse)) {
        std::cout << "[save] no valid solution yet" << std::endl;
        return false;
    }
    if (!save_mono_calib(state.cli.save_calib_path, scale, shift)) {
        std::cout << "[save] failed to write " << state.cli.save_calib_path << std::endl;
        return false;
    }
    std::cout << "[save] wrote " << state.cli.save_calib_path
              << " scale=" << scale
              << " shift=" << shift
              << " rmse=" << rmse << "m" << std::endl;
    return true;
}

cv::Mat renderCanvas(const AppState& state) {
    cv::Mat left_bgr;
    cv::cvtColor(state.current_ir_u8, left_bgr, cv::COLOR_GRAY2BGR);
    cv::Mat right_bgr = colorizeDepth(state.current_depth_m);
    cv::Mat canvas;
    cv::hconcat(left_bgr, right_bgr, canvas);

    const int h = left_bgr.rows;
    const int w = left_bgr.cols;
    cv::putText(canvas, "IR " + state.current_frame_name, {12, 24},
                cv::FONT_HERSHEY_SIMPLEX, 0.65, {0, 255, 255}, 2, cv::LINE_AA);
    cv::putText(canvas, "Pred Depth", {w + 12, 24},
                cv::FONT_HERSHEY_SIMPLEX, 0.65, {0, 255, 255}, 2, cv::LINE_AA);
    cv::putText(canvas, currentSolutionText(state), {12, h - 44},
                cv::FONT_HERSHEY_SIMPLEX, 0.56, {255, 255, 255}, 2, cv::LINE_AA);
    cv::putText(canvas, "left click:add sample  space:pause  n:next  u:undo  s:save  q:quit",
                {12, h - 18}, cv::FONT_HERSHEY_SIMPLEX, 0.48, {180, 220, 180}, 1, cv::LINE_AA);
    if (state.paused) {
        cv::putText(canvas, "PAUSED", {w - 40, 28},
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, {0, 200, 255}, 2, cv::LINE_AA);
    }
    if (state.last_point.has_value()) {
        const cv::Point p = *state.last_point;
        cv::circle(canvas, p, 5, {255, 255, 0}, 2, cv::LINE_AA);
        cv::circle(canvas, {p.x + w, p.y}, 5, {255, 255, 0}, 2, cv::LINE_AA);
    }
    return canvas;
}

void addPointSample(AppState& state, const cv::Point& pixel) {
    if (state.current_depth_m.empty()) return;
    if (pixel.x < 0 || pixel.y < 0 ||
        pixel.x >= state.current_depth_m.cols || pixel.y >= state.current_depth_m.rows) {
        return;
    }
    const float pred_depth_m = state.current_depth_m.at<float>(pixel.y, pixel.x);
    if (!std::isfinite(pred_depth_m) || pred_depth_m <= 1e-6f) {
        std::cout << "[click] invalid predicted depth at (" << pixel.x << "," << pixel.y << ")" << std::endl;
        return;
    }

    state.paused = true;
    state.last_point = pixel;
    std::cout << "[point-depth] frame=" << state.current_frame_name
              << " pixel=(" << pixel.x << "," << pixel.y << ")"
              << " pred=" << pred_depth_m
              << " m, input true camera-to-point depth [m/cm/mm]: " << std::flush;

    std::string line;
    if (!std::getline(std::cin, line)) {
        std::cin.clear();
        std::cout << "\n[input] cancelled" << std::endl;
        return;
    }

    float true_depth_m = 0.f;
    if (!parseMetricValue(line, true_depth_m)) {
        std::cout << "[input] invalid distance, ignored" << std::endl;
        return;
    }

    state.samples.push_back(PointDepthSample{pixel, pred_depth_m, true_depth_m, state.current_frame_name});

    float scale = 1.f;
    float shift = 0.f;
    float rmse = 0.f;
    if (solvePointDepth(state.samples, state.cli.assume_zero_shift, scale, shift, rmse)) {
        std::cout << "[point-depth] add frame=" << state.current_frame_name
                  << " pixel=(" << pixel.x << "," << pixel.y << ")"
                  << " pred=" << pred_depth_m << "m"
                  << " true=" << true_depth_m << "m"
                  << " -> scale=" << scale
                  << " shift=" << shift
                  << " rmse=" << rmse << "m" << std::endl;
    }
}

void onMouse(int event, int x, int y, int /*flags*/, void* userdata) {
    if (event != cv::EVENT_LBUTTONDOWN || userdata == nullptr) return;
    auto* state = static_cast<AppState*>(userdata);
    if (state->current_ir_u8.empty()) return;
    const int w = state->current_ir_u8.cols;
    if (y < 0 || y >= state->current_ir_u8.rows) return;
    if (x < 0 || x >= 2 * w) return;
    addPointSample(*state, cv::Point(x < w ? x : x - w, y));
}

}  // namespace

int main(int argc, char** argv) {
    CliOptions cli;
    if (!parseArgs(argc, argv, cli)) {
        printUsage(argv[0]);
        return 1;
    }
    if (cli.show_help) {
        printUsage(argv[0]);
        return 0;
    }
    if (cli.onnx_path.empty() || cli.input_size.width <= 0 || cli.input_size.height <= 0) {
        printUsage(argv[0]);
        return 1;
    }
    if (cli.mode == InputMode::IRDir && cli.ir_dir.empty()) {
        printUsage(argv[0]);
        return 1;
    }

    AppState state;
    state.cli = cli;
    if (cli.mode == InputMode::Camera) {
        if (!openCameraV4L2(cli.camera_id, cli.camera_fps, state.cap)) {
            std::cerr << "failed to open V4L2 camera_id=" << cli.camera_id << std::endl;
            return 1;
        }
        std::cout << "[input] camera backend=v4l2 id=" << cli.camera_id
                  << " requested_fps=" << cli.camera_fps << std::endl;
    } else {
        if (!collectImageFiles(cli.ir_dir, state.ir_files)) {
            std::cerr << "no images found in " << cli.ir_dir << std::endl;
            return 1;
        }
        std::cout << "[input] ir-dir frames=" << state.ir_files.size()
                  << " playback_fps=" << cli.fps << std::endl;
    }
    if (!loadCurrentFrame(state)) {
        return 1;
    }

    std::cout << "[guide] realtime point-depth mode: click one point, then type the real camera-to-point distance." << std::endl;
    std::cout << "[guide] one point solves scale with shift=0; two or more points fit scale+shift unless --assume-zero-shift." << std::endl;

    const std::string win_name = "lite_mono_calib_live_cpp";
    cv::namedWindow(win_name, cv::WINDOW_NORMAL);
    cv::setMouseCallback(win_name, onMouse, &state);

    const float playback_fps = (cli.mode == InputMode::Camera) ? cli.camera_fps : cli.fps;
    const int delay_ms = std::max(1, static_cast<int>(std::lround(1000.0 / std::max(playback_fps, 0.1f))));
    while (true) {
        cv::Mat canvas = renderCanvas(state);
        cv::imshow(win_name, canvas);
        const int key = cv::waitKey(state.paused ? 50 : delay_ms) & 0xFF;
        if (key == 'q') {
            break;
        } else if (key == ' ') {
            state.paused = !state.paused;
        } else if (key == 'n') {
            state.paused = true;
            if (cli.mode == InputMode::IRDir) {
                state.frame_idx = (state.frame_idx + 1) % state.ir_files.size();
            }
            if (!loadCurrentFrame(state)) break;
        } else if (key == 'u') {
            if (!state.samples.empty()) {
                state.samples.pop_back();
                std::cout << "[undo] removed last sample" << std::endl;
            }
        } else if (key == 's') {
            (void)saveCurrentSolution(state);
        }

        if (!state.paused) {
            if (cli.mode == InputMode::IRDir) {
                state.frame_idx = (state.frame_idx + 1) % state.ir_files.size();
            }
            if (!loadCurrentFrame(state)) break;
        }
    }

    cv::destroyWindow(win_name);
    return 0;
}
