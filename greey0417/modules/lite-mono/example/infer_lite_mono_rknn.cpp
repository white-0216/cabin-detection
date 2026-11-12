#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>
#include "rknn_api.h"
/*

cd /home/kickpi/dms-final-camera-0330/modules/lite-mono/example
RKNN_RT=/home/kickpi/dms-final-camera-0330/third_party/librknn_api

g++ -std=c++17 infer_lite_mono_rknn.cpp -o infer_lite_mono_rknn \
  -I$RKNN_RT/include \
  -L$RKNN_RT/aarch64 -lrknnrt \
  `pkg-config --cflags --libs opencv4`

export LD_LIBRARY_PATH=$RKNN_RT/aarch64:$LD_LIBRARY_PATH

export RKNN_LOG_LEVEL=4
./infer_lite_mono_rknn \
  --model /home/kickpi/Dms-Oms-v2/models/lite-mono/lite_mono_full_fp16_newversion.rknn \
  --ir /home/kickpi/Dms-Oms-v2/data/ir/4.png \
  --out_dir output/rknn_infer_cpp_debug \
  --input_size 384 384 \
  --core_mask 0 \
  --loop 3 \
  --stable_mode
./infer_lite_mono_rknn \
  --model models/lite-mono/lite_mono_full_fp16_fa.rknn \
  --ir-dir /path/to/ir \
  --out_dir output/lite_mono_ir_dir \
  --input_size 384 384 \
  --core_mask 0 \
  --no-display

./infer_lite_mono_rknn \
  --model models/lite-mono/lite_mono_full_fp16_fa.rknn \
  --camera 0 \
  --camera-fps 15 \
  --max-frames 200 \
  --out_dir output/lite_mono_camera \
  --input_size 384 384 \
  --core_mask 0
  
g++ -std=c++17 modules/lite-mono/example/infer_lite_mono_rknn.cpp -o infer_lite_mono_rknn \
  -I$RKNN_RT/include \
  -L$RKNN_RT/aarch64 -lrknnrt \
  `pkg-config --cflags --libs opencv4`

./infer_lite_mono_rknn \
  --model /path/to/weights19_old_encoder.rknn \
  --ir-dir /home/kickpi/dms-mp4-belt-pose/data/0205夜晚/ir \
  --out_dir output/encoder_stress \
  --input_size 384 384 \
  --core_mask 0 \
  --generic-output \
  --no-display


*/
struct Options {
  std::string model = "lite_mono_full_int8.rknn";
  std::string ir;
  std::string ir_dir;
  std::string out_dir = "output/rknn_infer_cpp";
  int input_h = -1;
  int input_w = -1;
  int loop_count = 1;
  bool enable_perf = false;
  bool stable_mode = true;  // use perf init flag without querying perf detail
  bool dump_input = false;
  std::string core_mask = "auto";  // auto/0/1/2/0_1/0_1_2/all
  int camera_id = -1;
  float camera_fps = 15.0f;
  int max_frames = -1;
  bool no_display = false;
  bool generic_output = false;
};

struct TensorShape {
  int n = 1;
  int c = 1;
  int h = 0;
  int w = 0;
};

static void PrintUsage(const char* prog) {
  std::cout << "Usage: " << prog
            << " (--ir <ir.png> | --ir-dir <dir> | --camera [id]) [--model model.rknn]"
            << " [--out_dir out_dir] [--input_size H W]"
            << " [--core_mask auto|0|1|2|0_1|0_1_2|all]"
            << " [--loop N] [--camera-fps F] [--max-frames N]"
            << " [--perf] [--stable_mode] [--dump_input] [--no-display]"
            << " [--generic-output]\n";
}

static bool ParseArgs(int argc, char** argv, Options& opts) {
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return false;
    }
    if (arg == "--model" && i + 1 < argc) {
      opts.model = argv[++i];
    } else if (arg == "--ir" && i + 1 < argc) {
      opts.ir = argv[++i];
    } else if (arg == "--ir-dir" && i + 1 < argc) {
      opts.ir_dir = argv[++i];
    } else if (arg == "--out_dir" && i + 1 < argc) {
      opts.out_dir = argv[++i];
    } else if (arg == "--input_size" && i + 2 < argc) {
      opts.input_h = std::stoi(argv[++i]);
      opts.input_w = std::stoi(argv[++i]);
    } else if (arg == "--loop" && i + 1 < argc) {
      opts.loop_count = std::stoi(argv[++i]);
    } else if (arg == "--perf") {
      opts.enable_perf = true;
    } else if (arg == "--stable_mode") {
      opts.stable_mode = true;
    } else if (arg == "--dump_input") {
      opts.dump_input = true;
    } else if (arg == "--core_mask" && i + 1 < argc) {
      opts.core_mask = argv[++i];
    } else if (arg == "--camera") {
      opts.camera_id = 0;
      if (i + 1 < argc) {
        const std::string next = argv[i + 1];
        if (!next.empty() && next[0] != '-') {
          opts.camera_id = std::stoi(argv[++i]);
        }
      }
    } else if (arg == "--camera-fps" && i + 1 < argc) {
      opts.camera_fps = std::stof(argv[++i]);
    } else if (arg == "--max-frames" && i + 1 < argc) {
      opts.max_frames = std::stoi(argv[++i]);
    } else if (arg == "--no-display") {
      opts.no_display = true;
    } else if (arg == "--generic-output") {
      opts.generic_output = true;
    } else {
      std::cerr << "Unknown or incomplete argument: " << arg << "\n";
      PrintUsage(argv[0]);
      return false;
    }
  }
  int input_mode_count = 0;
  if (!opts.ir.empty()) ++input_mode_count;
  if (!opts.ir_dir.empty()) ++input_mode_count;
  if (opts.camera_id >= 0) ++input_mode_count;
  if (input_mode_count != 1) {
    std::cerr << "exactly one of --ir, --ir-dir, --camera is required.\n";
    PrintUsage(argv[0]);
    return false;
  }
  if (opts.loop_count <= 0) {
    std::cerr << "--loop must be > 0\n";
    return false;
  }
  if (opts.camera_fps <= 0.f || !std::isfinite(opts.camera_fps)) {
    std::cerr << "--camera-fps must be > 0\n";
    return false;
  }
  if (opts.max_frames == 0) {
    std::cerr << "--max-frames must be -1 or > 0\n";
    return false;
  }
  return true;
}

static const char* RknnErrStr(int ret) {
  switch (ret) {
    case RKNN_SUCC:
      return "RKNN_SUCC";
    case RKNN_ERR_FAIL:
      return "RKNN_ERR_FAIL";
    case RKNN_ERR_TIMEOUT:
      return "RKNN_ERR_TIMEOUT";
    case RKNN_ERR_DEVICE_UNAVAILABLE:
      return "RKNN_ERR_DEVICE_UNAVAILABLE";
    case RKNN_ERR_MALLOC_FAIL:
      return "RKNN_ERR_MALLOC_FAIL";
    case RKNN_ERR_PARAM_INVALID:
      return "RKNN_ERR_PARAM_INVALID";
    case RKNN_ERR_MODEL_INVALID:
      return "RKNN_ERR_MODEL_INVALID";
    case RKNN_ERR_CTX_INVALID:
      return "RKNN_ERR_CTX_INVALID";
    case RKNN_ERR_INPUT_INVALID:
      return "RKNN_ERR_INPUT_INVALID";
    case RKNN_ERR_OUTPUT_INVALID:
      return "RKNN_ERR_OUTPUT_INVALID";
    case RKNN_ERR_DEVICE_UNMATCH:
      return "RKNN_ERR_DEVICE_UNMATCH";
    case RKNN_ERR_INCOMPATILE_PRE_COMPILE_MODEL:
      return "RKNN_ERR_INCOMPATILE_PRE_COMPILE_MODEL";
    case RKNN_ERR_INCOMPATILE_OPTIMIZATION_LEVEL_VERSION:
      return "RKNN_ERR_INCOMPATILE_OPTIMIZATION_LEVEL_VERSION";
    case RKNN_ERR_TARGET_PLATFORM_UNMATCH:
      return "RKNN_ERR_TARGET_PLATFORM_UNMATCH";
    default:
      return "RKNN_ERR_UNKNOWN";
  }
}

static bool ParseCoreMask(const std::string& s, rknn_core_mask& mask) {
  if (s == "auto") {
    mask = RKNN_NPU_CORE_AUTO;
    return true;
  }
  if (s == "0") {
    mask = RKNN_NPU_CORE_0;
    return true;
  }
  if (s == "1") {
    mask = RKNN_NPU_CORE_1;
    return true;
  }
  if (s == "2") {
    mask = RKNN_NPU_CORE_2;
    return true;
  }
  if (s == "0_1") {
    mask = RKNN_NPU_CORE_0_1;
    return true;
  }
  if (s == "0_1_2") {
    mask = RKNN_NPU_CORE_0_1_2;
    return true;
  }
  if (s == "all") {
    mask = RKNN_NPU_CORE_ALL;
    return true;
  }
  return false;
}

static float PercentileFromVector(std::vector<float> data, float percentile) {
  if (data.empty()) return 0.f;
  percentile = std::clamp(percentile, 0.f, 100.f);
  size_t k = static_cast<size_t>((percentile / 100.f) * static_cast<float>(data.size() - 1));
  std::nth_element(data.begin(), data.begin() + k, data.end());
  return data[k];
}

static float PercentileFromMat(const cv::Mat& mat_f32, float percentile) {
  std::vector<float> vals(mat_f32.total());
  std::memcpy(vals.data(), mat_f32.ptr<float>(0), vals.size() * sizeof(float));
  return PercentileFromVector(std::move(vals), percentile);
}

static bool CollectImageFiles(const std::string& dir,
                              std::vector<std::filesystem::path>& files) {
  namespace fs = std::filesystem;
  files.clear();
  if (!fs::exists(dir) || !fs::is_directory(dir)) return false;
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    std::string ext = entry.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" ||
        ext == ".bmp" || ext == ".tif" || ext == ".tiff") {
      files.push_back(entry.path());
    }
  }
  std::sort(files.begin(), files.end());
  return !files.empty();
}

static bool OpenCameraV4L2(int camera_id, float target_fps, cv::VideoCapture& cap) {
  if (!cap.open(camera_id, cv::CAP_V4L2)) {
    return false;
  }
  cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
  cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
  cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
  cap.set(cv::CAP_PROP_FPS, target_fps);
  return cap.isOpened();
}

static bool IsLikelyGrayLikeBgr(const cv::Mat& bgr) {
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
  return max_mean_diff <= 2.0;
}

static cv::Mat MakeContrastStretchedBgr(const cv::Mat& ir_raw) {
  if (ir_raw.empty()) return cv::Mat();
  cv::Mat ir_f32;
  ir_raw.convertTo(ir_f32, CV_32F);
  float lo = PercentileFromMat(ir_f32, 2.f);
  float hi = PercentileFromMat(ir_f32, 98.f);
  cv::Mat ir_u8;
  if (hi > lo) {
    cv::Mat ir_norm = (ir_f32 - lo) / (hi - lo);
    cv::min(ir_norm, 1.0f, ir_norm);
    cv::max(ir_norm, 0.0f, ir_norm);
    ir_norm.convertTo(ir_u8, CV_8U, 255.0);
  } else {
    ir_u8 = cv::Mat::zeros(ir_raw.size(), CV_8U);
  }
  cv::Mat ir_bgr;
  cv::cvtColor(ir_u8, ir_bgr, cv::COLOR_GRAY2BGR);
  return ir_bgr;
}

static cv::Mat PreprocessIrMat(const cv::Mat& ir_input, int input_h, int input_w,
                               int& orig_h, int& orig_w,
                               cv::Mat* ir_raw_out = nullptr,
                               cv::Mat* ir_vis_bgr_out = nullptr,
                               std::string* rule_out = nullptr) {
  if (ir_input.empty()) {
    throw std::runtime_error("input frame is empty");
  }

  cv::Mat ir_raw;
  std::string rule;
  if (ir_input.channels() == 1) {
    ir_raw = ir_input;
    rule = "single-channel -> original ir_raw";
  } else if (ir_input.channels() == 3) {
    if (IsLikelyGrayLikeBgr(ir_input)) {
      cv::cvtColor(ir_input, ir_raw, cv::COLOR_BGR2GRAY);
      rule = "BGR(gray-like) -> raw gray";
    } else {
      cv::cvtColor(ir_input, ir_raw, cv::COLOR_BGR2GRAY);
      rule = "BGR(color) -> gray";
    }
  } else if (ir_input.channels() == 4) {
    cv::Mat bgr;
    cv::cvtColor(ir_input, bgr, cv::COLOR_BGRA2BGR);
    cv::cvtColor(bgr, ir_raw, cv::COLOR_BGR2GRAY);
    rule = "BGRA -> gray";
  } else {
    throw std::runtime_error("unsupported input channels: " + std::to_string(ir_input.channels()));
  }

  orig_h = ir_raw.rows;
  orig_w = ir_raw.cols;
  if (ir_raw_out) *ir_raw_out = ir_raw.clone();
  if (ir_vis_bgr_out) *ir_vis_bgr_out = MakeContrastStretchedBgr(ir_raw);
  if (rule_out) *rule_out = rule;

  cv::Mat ir_f32;
  ir_raw.convertTo(ir_f32, CV_32F);
  float lo = PercentileFromMat(ir_f32, 2.f);
  float hi = PercentileFromMat(ir_f32, 98.f);
  cv::Mat ir_norm;
  if (hi > lo) {
    ir_norm = (ir_f32 - lo) / (hi - lo);
  } else {
    ir_norm = ir_f32 - lo;
  }
  cv::min(ir_norm, 1.0f, ir_norm);
  cv::max(ir_norm, 0.0f, ir_norm);

  cv::Mat ir_resized;
  cv::resize(ir_norm, ir_resized, cv::Size(input_w, input_h), 0, 0, cv::INTER_LINEAR);
  return ir_resized;
}

static TensorShape ParseTensorShape(const rknn_tensor_attr& attr) {
  TensorShape s;
  if (attr.n_dims >= 4) {
    if (attr.fmt == RKNN_TENSOR_NHWC) {
      s.n = static_cast<int>(attr.dims[0]);
      s.h = static_cast<int>(attr.dims[1]);
      s.w = static_cast<int>(attr.dims[2]);
      s.c = static_cast<int>(attr.dims[3]);
    } else {
      s.n = static_cast<int>(attr.dims[0]);
      s.c = static_cast<int>(attr.dims[1]);
      s.h = static_cast<int>(attr.dims[2]);
      s.w = static_cast<int>(attr.dims[3]);
    }
  } else if (attr.n_dims == 3) {
    if (attr.fmt == RKNN_TENSOR_NHWC) {
      s.h = static_cast<int>(attr.dims[0]);
      s.w = static_cast<int>(attr.dims[1]);
      s.c = static_cast<int>(attr.dims[2]);
    } else {
      s.c = static_cast<int>(attr.dims[0]);
      s.h = static_cast<int>(attr.dims[1]);
      s.w = static_cast<int>(attr.dims[2]);
    }
  } else if (attr.n_dims == 2) {
    s.h = static_cast<int>(attr.dims[0]);
    s.w = static_cast<int>(attr.dims[1]);
    s.c = 1;
  } else if (attr.n_dims == 1) {
    s.h = 1;
    s.w = static_cast<int>(attr.dims[0]);
    s.c = 1;
  }
  return s;
}

static TensorShape ParseOutputShape(const rknn_tensor_attr& attr, size_t total_elem,
                                    int fallback_h, int fallback_w) {
  TensorShape s = ParseTensorShape(attr);
  if (s.h <= 0 || s.w <= 0 || s.c <= 0 || static_cast<size_t>(s.h) * s.w * s.c > total_elem) {
    if (fallback_h > 0 && fallback_w > 0 &&
        static_cast<size_t>(fallback_h) * fallback_w <= total_elem) {
      s.h = fallback_h;
      s.w = fallback_w;
      s.c = static_cast<int>(total_elem / (static_cast<size_t>(fallback_h) * fallback_w));
      s.c = std::max(1, s.c);
    } else {
      int sq = static_cast<int>(std::round(std::sqrt(static_cast<double>(total_elem))));
      if (static_cast<size_t>(sq) * sq == total_elem) {
        s.h = sq;
        s.w = sq;
      } else {
        s.h = 1;
        s.w = static_cast<int>(total_elem);
      }
      s.c = 1;
    }
  }
  return s;
}

static inline int ClampInt(int v, int lo, int hi) {
  return std::max(lo, std::min(v, hi));
}

static void PackInputNchwFloat(const cv::Mat& ir_norm, std::vector<float>& out) {
  const int h = ir_norm.rows;
  const int w = ir_norm.cols;
  const int hw = h * w;
  out.resize(3 * hw);
  for (int y = 0; y < h; ++y) {
    const float* row = ir_norm.ptr<float>(y);
    for (int x = 0; x < w; ++x) {
      float v = row[x];
      out[0 * hw + y * w + x] = v;
      out[1 * hw + y * w + x] = v;
      out[2 * hw + y * w + x] = v;
    }
  }
}

static void PackInputNhwcFloat(const cv::Mat& ir_norm, std::vector<float>& out) {
  const int h = ir_norm.rows;
  const int w = ir_norm.cols;
  out.resize(3 * h * w);
  for (int y = 0; y < h; ++y) {
    const float* row = ir_norm.ptr<float>(y);
    for (int x = 0; x < w; ++x) {
      float v = row[x];
      size_t base = static_cast<size_t>(y * w + x) * 3;
      out[base + 0] = v;
      out[base + 1] = v;
      out[base + 2] = v;
    }
  }
}

static void PackInputNchwInt8(const cv::Mat& ir_norm, std::vector<int8_t>& out,
                              float scale, int32_t zp) {
  const int h = ir_norm.rows;
  const int w = ir_norm.cols;
  const int hw = h * w;
  out.resize(3 * hw);
  for (int y = 0; y < h; ++y) {
    const float* row = ir_norm.ptr<float>(y);
    for (int x = 0; x < w; ++x) {
      float v = row[x];
      int q = (scale > 1e-12f) ? static_cast<int>(std::round(v / scale + static_cast<float>(zp)))
                               : static_cast<int>(std::round(v * 255.f)) - 128;
      int8_t q8 = static_cast<int8_t>(ClampInt(q, -128, 127));
      out[0 * hw + y * w + x] = q8;
      out[1 * hw + y * w + x] = q8;
      out[2 * hw + y * w + x] = q8;
    }
  }
}

static void PackInputNhwcInt8(const cv::Mat& ir_norm, std::vector<int8_t>& out,
                              float scale, int32_t zp) {
  const int h = ir_norm.rows;
  const int w = ir_norm.cols;
  out.resize(3 * h * w);
  for (int y = 0; y < h; ++y) {
    const float* row = ir_norm.ptr<float>(y);
    for (int x = 0; x < w; ++x) {
      float v = row[x];
      int q = (scale > 1e-12f) ? static_cast<int>(std::round(v / scale + static_cast<float>(zp)))
                               : static_cast<int>(std::round(v * 255.f)) - 128;
      int8_t q8 = static_cast<int8_t>(ClampInt(q, -128, 127));
      size_t base = static_cast<size_t>(y * w + x) * 3;
      out[base + 0] = q8;
      out[base + 1] = q8;
      out[base + 2] = q8;
    }
  }
}

static void PackInputNchwUint8(const cv::Mat& ir_norm, std::vector<uint8_t>& out,
                               float scale, int32_t zp) {
  const int h = ir_norm.rows;
  const int w = ir_norm.cols;
  const int hw = h * w;
  out.resize(3 * hw);
  for (int y = 0; y < h; ++y) {
    const float* row = ir_norm.ptr<float>(y);
    for (int x = 0; x < w; ++x) {
      float v = row[x];
      int q = (scale > 1e-12f) ? static_cast<int>(std::round(v / scale + static_cast<float>(zp)))
                               : static_cast<int>(std::round(v * 255.f));
      uint8_t q8 = static_cast<uint8_t>(ClampInt(q, 0, 255));
      out[0 * hw + y * w + x] = q8;
      out[1 * hw + y * w + x] = q8;
      out[2 * hw + y * w + x] = q8;
    }
  }
}

static void PackInputNhwcUint8(const cv::Mat& ir_norm, std::vector<uint8_t>& out,
                               float scale, int32_t zp) {
  const int h = ir_norm.rows;
  const int w = ir_norm.cols;
  out.resize(3 * h * w);
  for (int y = 0; y < h; ++y) {
    const float* row = ir_norm.ptr<float>(y);
    for (int x = 0; x < w; ++x) {
      float v = row[x];
      int q = (scale > 1e-12f) ? static_cast<int>(std::round(v / scale + static_cast<float>(zp)))
                               : static_cast<int>(std::round(v * 255.f));
      uint8_t q8 = static_cast<uint8_t>(ClampInt(q, 0, 255));
      size_t base = static_cast<size_t>(y * w + x) * 3;
      out[base + 0] = q8;
      out[base + 1] = q8;
      out[base + 2] = q8;
    }
  }
}

static cv::Mat ExtractDispMap(const float* out_data, size_t total_elem,
                              const rknn_tensor_attr& out_attr,
                              int fallback_h, int fallback_w) {
  TensorShape s = ParseOutputShape(out_attr, total_elem, fallback_h, fallback_w);
  const size_t hw = static_cast<size_t>(s.h) * s.w;
  if (hw == 0 || hw > total_elem) {
    throw std::runtime_error("Invalid output tensor shape.");
  }

  cv::Mat disp(s.h, s.w, CV_32F);

  if (out_attr.n_dims >= 4 && out_attr.fmt == RKNN_TENSOR_NHWC && s.c > 1) {
    for (int y = 0; y < s.h; ++y) {
      float* dst = disp.ptr<float>(y);
      for (int x = 0; x < s.w; ++x) {
        size_t src_idx = (static_cast<size_t>(y) * s.w + x) * s.c;
        dst[x] = out_data[src_idx];
      }
    }
  } else {
    std::memcpy(disp.ptr<float>(0), out_data, hw * sizeof(float));
  }

  return disp;
}

static cv::Mat DispToDepth(const cv::Mat& disp) {
  cv::Mat depth(disp.rows, disp.cols, CV_32F);
  for (int y = 0; y < disp.rows; ++y) {
    const float* s = disp.ptr<float>(y);
    float* d = depth.ptr<float>(y);
    for (int x = 0; x < disp.cols; ++x) {
      d[x] = (s[x] > 1e-6f) ? (1.0f / s[x]) : 0.0f;
    }
  }
  return depth;
}

static cv::Mat ColorizeDepth(const cv::Mat& depth) {
  std::vector<float> valid;
  valid.reserve(depth.total());
  for (int y = 0; y < depth.rows; ++y) {
    const float* row = depth.ptr<float>(y);
    for (int x = 0; x < depth.cols; ++x) {
      float v = row[x];
      if (std::isfinite(v) && v > 0.f) valid.push_back(v);
    }
  }

  float vmin = 0.f;
  float vmax = 1.f;
  if (!valid.empty()) {
    auto [mn_it, mx_it] = std::minmax_element(valid.begin(), valid.end());
    vmin = *mn_it;
    vmax = PercentileFromVector(valid, 95.f);
    if (vmax <= vmin) vmax = *mx_it;
  } else {
    double mn = 0.0, mx = 1.0;
    cv::minMaxLoc(depth, &mn, &mx);
    vmin = static_cast<float>(mn);
    vmax = static_cast<float>(mx);
  }
  if (vmax <= vmin) vmax = vmin + 1e-6f;

  cv::Mat norm(depth.size(), CV_32F);
  norm = (depth - vmin) / (vmax - vmin);
  cv::min(norm, 1.0f, norm);
  cv::max(norm, 0.0f, norm);

  cv::Mat norm_u8;
  norm.convertTo(norm_u8, CV_8U, 255.0);

  cv::Mat colored;
  cv::applyColorMap(norm_u8, colored, cv::COLORMAP_MAGMA);
  return colored;
}

static bool SaveNpyFloat32(const std::string& path, const cv::Mat& arr_f32) {
  if (arr_f32.type() != CV_32F || !arr_f32.isContinuous()) return false;

  std::ofstream ofs(path, std::ios::binary);
  if (!ofs.is_open()) return false;

  const char magic[] = {static_cast<char>(0x93), 'N', 'U', 'M', 'P', 'Y'};
  ofs.write(magic, sizeof(magic));
  const uint8_t version[2] = {1, 0};
  ofs.write(reinterpret_cast<const char*>(version), 2);

  std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                       std::to_string(arr_f32.rows) + ", " +
                       std::to_string(arr_f32.cols) + "), }";
  size_t preamble = 6 + 2 + 2;
  size_t pad = 16 - ((preamble + header.size() + 1) % 16);
  if (pad == 16) pad = 0;
  header.append(pad, ' ');
  header.push_back('\n');

  uint16_t hlen = static_cast<uint16_t>(header.size());
  ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
  ofs.write(header.data(), header.size());

  const size_t bytes = arr_f32.total() * sizeof(float);
  ofs.write(reinterpret_cast<const char*>(arr_f32.ptr<float>(0)), bytes);
  return ofs.good();
}

template <typename T>
static void PrintInputStats(const std::vector<T>& data, const char* name) {
  if (data.empty()) {
    std::cout << name << " stats: empty\n";
    return;
  }
  double min_v = static_cast<double>(data[0]);
  double max_v = static_cast<double>(data[0]);
  long double sum = 0.0;
  for (const auto& v : data) {
    const double dv = static_cast<double>(v);
    min_v = std::min(min_v, dv);
    max_v = std::max(max_v, dv);
    sum += dv;
  }
  const double mean = static_cast<double>(sum / static_cast<long double>(data.size()));
  std::cout << name << " stats: n=" << data.size() << " min=" << min_v
            << " max=" << max_v << " mean=" << mean << "\n";
}

static void PrintFloatBufferStats(const float* data, size_t n, const std::string& name) {
  if (data == nullptr || n == 0) {
    std::cout << name << " stats: empty\n";
    return;
  }
  double min_v = static_cast<double>(data[0]);
  double max_v = static_cast<double>(data[0]);
  long double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double dv = static_cast<double>(data[i]);
    min_v = std::min(min_v, dv);
    max_v = std::max(max_v, dv);
    sum += dv;
  }
  const double mean = static_cast<double>(sum / static_cast<long double>(n));
  std::cout << name << " stats: n=" << n
            << " min=" << min_v
            << " max=" << max_v
            << " mean=" << mean << "\n";
}

static void PrintMemInfo(rknn_context ctx) {
  rknn_mem_size mem_size;
  std::memset(&mem_size, 0, sizeof(mem_size));
  const int ret = rknn_query(ctx, RKNN_QUERY_MEM_SIZE, &mem_size, sizeof(mem_size));
  if (ret != RKNN_SUCC) {
    std::cerr << "[Warn] RKNN_QUERY_MEM_SIZE failed, ret=" << ret
              << " (" << RknnErrStr(ret) << ")\n";
    return;
  }
  std::cout << "Model memory:"
            << " weight=" << mem_size.total_weight_size
            << "B internal=" << mem_size.total_internal_size
            << "B dma=" << mem_size.total_dma_allocated_size
            << "B sram_total=" << mem_size.total_sram_size
            << "B sram_free=" << mem_size.free_sram_size
            << "B\n";
}

static void PrintCustomString(rknn_context ctx) {
  rknn_custom_string custom;
  std::memset(&custom, 0, sizeof(custom));
  const int ret = rknn_query(ctx, RKNN_QUERY_CUSTOM_STRING, &custom, sizeof(custom));
  if (ret == RKNN_SUCC && std::strlen(custom.string) > 0) {
    std::cout << "Model custom string: " << custom.string << "\n";
  }
}

static void PrintTensorAttr(const char* tag, const rknn_tensor_attr& attr) {
  std::cout << tag
            << ": idx=" << attr.index
            << " name=" << attr.name
            << " type=" << get_type_string(attr.type)
            << " fmt=" << get_format_string(attr.fmt)
            << " qnt=" << get_qnt_type_string(attr.qnt_type)
            << " zp=" << attr.zp
            << " scale=" << attr.scale
            << " dims=[";
  for (uint32_t i = 0; i < attr.n_dims; ++i) {
    std::cout << attr.dims[i];
    if (i + 1 < attr.n_dims) std::cout << ",";
  }
  std::cout << "]\n";
}

struct RknnContextGuard {
  rknn_context* ctx = nullptr;
  ~RknnContextGuard() {
    if (ctx != nullptr && *ctx != 0) {
      rknn_destroy(*ctx);
      *ctx = 0;
    }
  }
};

int main(int argc, char** argv) {
  Options opts;
  if (!ParseArgs(argc, argv, opts)) {
    return (argc > 1) ? 1 : 0;
  }

  rknn_context ctx = 0;
  RknnContextGuard ctx_guard{&ctx};

  try {
    namespace fs = std::filesystem;
    fs::create_directories(opts.out_dir);

    uint32_t init_flag =
        (opts.enable_perf || opts.stable_mode) ? RKNN_FLAG_COLLECT_PERF_MASK : 0;
    int ret = rknn_init(&ctx, (void*)opts.model.c_str(), 0, init_flag, nullptr);
    if (ret != RKNN_SUCC) {
      throw std::runtime_error("rknn_init failed, ret=" + std::to_string(ret) + " (" +
                               RknnErrStr(ret) + ")");
    }

    rknn_sdk_version sdk_ver;
    std::memset(&sdk_ver, 0, sizeof(sdk_ver));
    if (rknn_query(ctx, RKNN_QUERY_SDK_VERSION, &sdk_ver, sizeof(sdk_ver)) == RKNN_SUCC) {
      std::cout << "RKNN API: " << sdk_ver.api_version
                << ", driver: " << sdk_ver.drv_version << "\n";
    }
    PrintCustomString(ctx);
    PrintMemInfo(ctx);

    rknn_core_mask core_mask = RKNN_NPU_CORE_AUTO;
    if (!ParseCoreMask(opts.core_mask, core_mask)) {
      throw std::runtime_error("Invalid --core_mask value: " + opts.core_mask);
    }
    ret = rknn_set_core_mask(ctx, core_mask);
    if (ret != RKNN_SUCC) {
      std::cerr << "[Warn] rknn_set_core_mask(" << opts.core_mask << ") failed, ret=" << ret
                << " (" << RknnErrStr(ret) << ")\n";
    }

    rknn_input_output_num io_num;
    std::memset(&io_num, 0, sizeof(io_num));
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC || io_num.n_input < 1 || io_num.n_output < 1) {
      throw std::runtime_error("rknn_query RKNN_QUERY_IN_OUT_NUM failed");
    }

    rknn_tensor_attr input_attr;
    std::memset(&input_attr, 0, sizeof(input_attr));
    input_attr.index = 0;
    ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &input_attr, sizeof(input_attr));
    if (ret != RKNN_SUCC) {
      throw std::runtime_error("rknn_query input attr failed");
    }

    PrintTensorAttr("Input", input_attr);
    std::vector<rknn_tensor_attr> output_attrs(io_num.n_output);
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
      std::memset(&output_attrs[i], 0, sizeof(rknn_tensor_attr));
      output_attrs[i].index = i;
      ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &output_attrs[i], sizeof(rknn_tensor_attr));
      if (ret != RKNN_SUCC) {
        throw std::runtime_error("rknn_query output attr failed, idx=" + std::to_string(i));
      }
      std::string tag = "Output[" + std::to_string(i) + "]";
      PrintTensorAttr(tag.c_str(), output_attrs[i]);
    }

    TensorShape in_shape = ParseTensorShape(input_attr);
    int input_h = (opts.input_h > 0) ? opts.input_h : in_shape.h;
    int input_w = (opts.input_w > 0) ? opts.input_w : in_shape.w;
    if (input_h <= 0 || input_w <= 0) {
      throw std::runtime_error("Cannot infer valid input_size. Please pass --input_size H W");
    }

    bool perf_printed = false;
    auto print_perf_once = [&]() {
      if (!opts.enable_perf || perf_printed) return;
      perf_printed = true;

      rknn_perf_run perf_run;
      std::memset(&perf_run, 0, sizeof(perf_run));
      int perf_ret = rknn_query(ctx, RKNN_QUERY_PERF_RUN, &perf_run, sizeof(perf_run));
      if (perf_ret == RKNN_SUCC) {
        std::cout << "Perf run duration: " << perf_run.run_duration << " us\n";
      } else {
        std::cerr << "[Warn] RKNN_QUERY_PERF_RUN failed, ret=" << perf_ret
                  << " (" << RknnErrStr(perf_ret) << ")\n";
      }

      rknn_perf_detail perf_detail;
      std::memset(&perf_detail, 0, sizeof(perf_detail));
      perf_ret = rknn_query(ctx, RKNN_QUERY_PERF_DETAIL, &perf_detail, sizeof(perf_detail));
      if (perf_ret == RKNN_SUCC && perf_detail.perf_data != nullptr) {
        std::cout << "Perf detail:\n" << perf_detail.perf_data << "\n";
      } else {
        std::cerr << "[Warn] RKNN_QUERY_PERF_DETAIL failed, ret=" << perf_ret
                  << " (" << RknnErrStr(perf_ret) << ")\n";
      }
    };

    auto run_one_frame = [&](const cv::Mat& raw_input,
                             const std::string& frame_tag,
                             bool print_input_info) -> int {
      std::vector<rknn_output> frame_outputs;
      bool frame_outputs_acquired = false;
      try {
        int orig_h = 0;
        int orig_w = 0;
        cv::Mat ir_raw;
        cv::Mat ir_vis_bgr;
        std::string input_rule;
        cv::Mat ir_norm = PreprocessIrMat(raw_input, input_h, input_w,
                                          orig_h, orig_w,
                                          &ir_raw, &ir_vis_bgr, &input_rule);
        if (print_input_info) {
          std::cout << "[input-format] " << frame_tag
                    << " raw=" << raw_input.cols << "x" << raw_input.rows
                    << " type=" << raw_input.type()
                    << " -> ir_raw=" << ir_raw.cols << "x" << ir_raw.rows
                    << " rule=" << input_rule << "\n";
        }

        if (opts.dump_input) {
          std::string input_npy =
              (fs::path(opts.out_dir) / (frame_tag + "_input_preproc.npy")).string();
          std::string input_png =
              (fs::path(opts.out_dir) / (frame_tag + "_input_preproc.png")).string();
          cv::Mat ir_norm_copy = ir_norm;
          if (!ir_norm_copy.isContinuous()) ir_norm_copy = ir_norm_copy.clone();
          SaveNpyFloat32(input_npy, ir_norm_copy);
          cv::Mat ir_u8;
          ir_norm.convertTo(ir_u8, CV_8U, 255.0);
          cv::imwrite(input_png, ir_u8);
        }

        std::vector<float> input_f32;
        std::vector<uint8_t> input_u8;
        std::vector<int8_t> input_i8;
        const bool use_nhwc = (input_attr.fmt == RKNN_TENSOR_NHWC);

        rknn_input input;
        std::memset(&input, 0, sizeof(input));
        input.index = 0;
        input.pass_through = 0;
        input.fmt = use_nhwc ? RKNN_TENSOR_NHWC : RKNN_TENSOR_NCHW;

        if (input_attr.type == RKNN_TENSOR_UINT8) {
          if (use_nhwc) {
            PackInputNhwcUint8(ir_norm, input_u8, input_attr.scale, input_attr.zp);
          } else {
            PackInputNchwUint8(ir_norm, input_u8, input_attr.scale, input_attr.zp);
          }
          if (print_input_info) PrintInputStats(input_u8, "Input[UINT8]");
          input.type = RKNN_TENSOR_UINT8;
          input.buf = input_u8.data();
          input.size = static_cast<uint32_t>(input_u8.size());
        } else if (input_attr.type == RKNN_TENSOR_INT8) {
          if (use_nhwc) {
            PackInputNhwcInt8(ir_norm, input_i8, input_attr.scale, input_attr.zp);
          } else {
            PackInputNchwInt8(ir_norm, input_i8, input_attr.scale, input_attr.zp);
          }
          if (print_input_info) PrintInputStats(input_i8, "Input[INT8]");
          input.type = RKNN_TENSOR_INT8;
          input.buf = input_i8.data();
          input.size = static_cast<uint32_t>(input_i8.size());
        } else {
          if (use_nhwc) {
            PackInputNhwcFloat(ir_norm, input_f32);
          } else {
            PackInputNchwFloat(ir_norm, input_f32);
          }
          if (print_input_info) PrintInputStats(input_f32, "Input[FLOAT]");
          input.type = RKNN_TENSOR_FLOAT32;
          input.buf = input_f32.data();
          input.size = static_cast<uint32_t>(input_f32.size() * sizeof(float));
        }

        int frame_ret = rknn_inputs_set(ctx, 1, &input);
        if (frame_ret != RKNN_SUCC) {
          throw std::runtime_error("rknn_inputs_set failed, ret=" + std::to_string(frame_ret) +
                                   " (" + RknnErrStr(frame_ret) + ")");
        }

        frame_outputs.resize(io_num.n_output);
        for (uint32_t i = 0; i < io_num.n_output; ++i) {
          frame_outputs[i].index = i;
          frame_outputs[i].want_float = 1;
          frame_outputs[i].is_prealloc = 0;
        }

        double last_run_ms = 0.0;
        for (int i = 0; i < opts.loop_count; ++i) {
          auto t0 = std::chrono::steady_clock::now();
          frame_ret = rknn_run(ctx, nullptr);
          if (frame_ret != RKNN_SUCC) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            std::cerr << "[Warn] rknn_run failed once at loop " << (i + 1)
                      << ", retrying after 2ms...\n";
            frame_ret = rknn_run(ctx, nullptr);
          }
          if (frame_ret != RKNN_SUCC) {
            throw std::runtime_error("rknn_run failed at loop " + std::to_string(i + 1) + "/" +
                                     std::to_string(opts.loop_count) + ", ret=" +
                                     std::to_string(frame_ret) + " (" + RknnErrStr(frame_ret) + ")");
          }

          frame_ret = rknn_outputs_get(ctx, io_num.n_output, frame_outputs.data(), nullptr);
          if (frame_ret != RKNN_SUCC) {
            throw std::runtime_error("rknn_outputs_get failed at loop " + std::to_string(i + 1) +
                                     "/" + std::to_string(opts.loop_count) + ", ret=" +
                                     std::to_string(frame_ret) + " (" + RknnErrStr(frame_ret) + ")");
          }

          auto t1 = std::chrono::steady_clock::now();
          last_run_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
          std::cout << "[" << frame_tag << "] loop " << (i + 1) << "/" << opts.loop_count
                    << " run+get = " << last_run_ms << " ms\n";

          if (i + 1 < opts.loop_count) {
            rknn_outputs_release(ctx, io_num.n_output, frame_outputs.data());
          } else {
            frame_outputs_acquired = true;
          }
        }

        print_perf_once();

        if (opts.generic_output) {
          for (uint32_t i = 0; i < io_num.n_output; ++i) {
            if (frame_outputs[i].buf == nullptr || frame_outputs[i].size < sizeof(float)) {
              std::cerr << "[Warn] output[" << i << "] empty\n";
              continue;
            }
            const float* out_data = static_cast<const float*>(frame_outputs[i].buf);
            const size_t out_elem = frame_outputs[i].size / sizeof(float);
            TensorShape out_shape =
                ParseOutputShape(output_attrs[i], out_elem, input_h, input_w);
            std::cout << "[" << frame_tag << "] output[" << i << "] shape="
                      << out_shape.n << "x" << out_shape.c << "x"
                      << out_shape.h << "x" << out_shape.w
                      << " bytes=" << frame_outputs[i].size << "\n";
            PrintFloatBufferStats(out_data, out_elem,
                                  "[" + frame_tag + "] output[" + std::to_string(i) + "]");
          }
        } else {
          if (frame_outputs[0].buf == nullptr || frame_outputs[0].size < sizeof(float)) {
            throw std::runtime_error("Empty output tensor.");
          }

          const float* out_data = static_cast<const float*>(frame_outputs[0].buf);
          const size_t out_elem = frame_outputs[0].size / sizeof(float);
          cv::Mat disp = ExtractDispMap(out_data, out_elem, output_attrs[0], input_h, input_w);

          cv::Mat depth = DispToDepth(disp);
          cv::Mat depth_up;
          cv::resize(depth, depth_up, cv::Size(orig_w, orig_h), 0, 0, cv::INTER_LINEAR);
          if (!depth_up.isContinuous()) depth_up = depth_up.clone();

          std::string npy_path =
              (fs::path(opts.out_dir) / (frame_tag + "_pred_depth.npy")).string();
          std::string png_path =
              (fs::path(opts.out_dir) / (frame_tag + "_pred_depth.png")).string();
          if (!SaveNpyFloat32(npy_path, depth_up)) {
            throw std::runtime_error("Failed to save npy: " + npy_path);
          }

          cv::Mat depth_color = ColorizeDepth(depth_up);
          if (!cv::imwrite(png_path, depth_color)) {
            throw std::runtime_error("Failed to save png: " + png_path);
          }
          std::cout << "Saved depth npy: " << npy_path << "\n";
          std::cout << "Saved depth png: " << png_path << "\n";

          if (!opts.no_display) {
            cv::Mat left = ir_vis_bgr.empty() ? MakeContrastStretchedBgr(ir_raw) : ir_vis_bgr;
            cv::Mat right = depth_color;
            if (!left.empty() && !right.empty() && left.size() != right.size()) {
              cv::resize(right, right, left.size(), 0, 0, cv::INTER_LINEAR);
            }
            cv::Mat show;
            if (!left.empty() && !right.empty()) {
              cv::hconcat(left, right, show);
            } else if (!right.empty()) {
              show = right;
            } else {
              show = left;
            }
            if (!show.empty()) {
              cv::putText(show, frame_tag, cv::Point(12, 28),
                          cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
              cv::imshow("lite_mono_rknn", show);
              const int key = cv::waitKey(1);
              if (key == 27 || key == 'q' || key == 'Q') {
                return 0;
              }
            }
          }
        }

        if (frame_outputs_acquired) {
          rknn_outputs_release(ctx, io_num.n_output, frame_outputs.data());
          frame_outputs_acquired = false;
        }
        return 1;
      } catch (const std::exception& e) {
        if (frame_outputs_acquired) {
          rknn_outputs_release(ctx, io_num.n_output, frame_outputs.data());
        }
        std::cerr << "[Error] frame " << frame_tag << ": " << e.what() << "\n";
        return -1;
      }
    };

    if (!opts.ir.empty()) {
      cv::Mat ir_input = cv::imread(opts.ir, cv::IMREAD_UNCHANGED);
      if (ir_input.empty()) {
        throw std::runtime_error("Failed to read IR image: " + opts.ir);
      }
      const int action = run_one_frame(ir_input, fs::path(opts.ir).stem().string(), true);
      return (action < 0) ? -1 : 0;
    }

    if (!opts.ir_dir.empty()) {
      std::vector<fs::path> ir_files;
      if (!CollectImageFiles(opts.ir_dir, ir_files)) {
        throw std::runtime_error("No image files found in directory: " + opts.ir_dir);
      }
      std::cout << "[ir-dir] frames=" << ir_files.size() << "\n";
      int processed = 0;
      for (size_t i = 0; i < ir_files.size(); ++i) {
        if (opts.max_frames > 0 && processed >= opts.max_frames) break;
        cv::Mat ir_input = cv::imread(ir_files[i].string(), cv::IMREAD_UNCHANGED);
        if (ir_input.empty()) {
          std::cerr << "[Warn] failed to read: " << ir_files[i] << "\n";
          continue;
        }
        const int action = run_one_frame(ir_input, ir_files[i].stem().string(), processed == 0);
        if (action < 0) return -1;
        if (action == 0) break;
        ++processed;
      }
      return 0;
    }

    cv::VideoCapture cap;
    if (!OpenCameraV4L2(opts.camera_id, opts.camera_fps, cap)) {
      throw std::runtime_error("failed to open camera via V4L2 id=" +
                               std::to_string(opts.camera_id));
    }
    std::cout << "[camera] backend=v4l2 id=" << opts.camera_id
              << " requested_fps=" << opts.camera_fps
              << " actual=" << static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH))
              << "x" << static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT))
              << " fps=" << cap.get(cv::CAP_PROP_FPS)
              << " buffer=" << cap.get(cv::CAP_PROP_BUFFERSIZE) << "\n";

    int frame_idx = 0;
    while (true) {
      if (opts.max_frames > 0 && frame_idx >= opts.max_frames) break;
      cv::Mat frame;
      cap >> frame;
      if (frame.empty()) {
        std::cerr << "[Warn] empty camera frame, stop\n";
        break;
      }
      const std::string tag = cv::format("frame_%06d", frame_idx);
      const int action = run_one_frame(frame, tag, frame_idx == 0);
      if (action < 0) return -1;
      if (action == 0) break;
      ++frame_idx;
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[Error] " << e.what() << "\n";
    return -1;
  }
}
