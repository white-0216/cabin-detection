#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <cstdint>
#include <cstring>
#include <limits>
#include <cmath>
#include <algorithm>
#include <array>

#include "detection.h" // for clampRect

namespace rtm_rknn {

// Default preprocessing parameters (match demo & pipeline)
inline constexpr int INPUT_W = 192;
inline constexpr int INPUT_H = 256;
inline constexpr float PADDING = 1.25f;
inline constexpr float SIMCC_SPLIT = 2.0f;

// Affine helper (borrowed from rtmpose demo)
inline cv::Mat get_transform(const cv::Point2f& center, const cv::Size2f& scale,
                             const cv::Size& out_size) {
    cv::Point2f src_dir(0, -0.5f * scale.height);
    cv::Point2f dst_dir(0, -0.5f * out_size.height);

    std::vector<cv::Point2f> src(3), dst(3);
    src[0] = center;
    src[1] = center + src_dir;
    src[2] = center + cv::Point2f(-src_dir.y, src_dir.x);
    dst[0] = cv::Point2f(out_size.width * 0.5f, out_size.height * 0.5f);
    dst[1] = dst[0] + dst_dir;
    dst[2] = dst[0] + cv::Point2f(-dst_dir.y, dst_dir.x);
    return cv::getAffineTransform(src, dst);
}

// Convert float32 to fp16 bit pattern (host side).
inline uint16_t f32_to_f16(float v) {
#if defined(__GNUC__)
    __fp16 h = static_cast<__fp16>(v);
    uint16_t out;
    std::memcpy(&out, &h, sizeof(out));
    return out;
#else
    // Very small fallback; not IEEE-perfect but sufficient for preprocessing.
    union { float f; uint32_t u; } un = {v};
    uint32_t sign = (un.u >> 16) & 0x8000;
    uint32_t mant = un.u & 0x7fffff;
    int exp = ((un.u >> 23) & 0xff) - 127 + 15;
    if (exp <= 0) {
        // subnormal/underflow
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        // overflow to inf
        return static_cast<uint16_t>(sign | 0x7c00);
    }
    uint16_t h = static_cast<uint16_t>(sign | (exp << 10) | (mant >> 13));
    return h;
#endif
}

// Convert fp16 bit pattern to float32 (host side).
inline float f16_to_f32(uint16_t v) {
#if defined(__GNUC__)
    __fp16 h;
    std::memcpy(&h, &v, sizeof(h));
    return static_cast<float>(h);
#else
    // Minimal fallback conversion for non-GNUC toolchains.
    uint32_t sign = (static_cast<uint32_t>(v & 0x8000)) << 16;
    uint32_t exp = (v >> 10) & 0x1f;
    uint32_t mant = v & 0x03ff;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // Normalize subnormal
            exp = 1;
            while ((mant & 0x0400) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03ff;
            uint32_t exp32 = exp + (127 - 15);
            out = sign | (exp32 << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000 | (mant << 13);
    } else {
        uint32_t exp32 = exp + (127 - 15);
        out = sign | (exp32 << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

// Preprocess one bbox: crop -> affine -> RGB -> normalize -> NHWC fp16 buffer.
inline bool preprocess_bbox(const cv::Mat& bgr, const cv::Rect& box,
                            std::vector<uint16_t>& input, cv::Mat& trans) {
    cv::Rect rect = clampRect(box, bgr.size());
    if (rect.area() <= 0) return false;

    float w = static_cast<float>(rect.width);
    float h = static_cast<float>(rect.height);
    cv::Point2f center(rect.x + w * 0.5f, rect.y + h * 0.5f);
    cv::Size2f scale(w * PADDING, h * PADDING);
    trans = get_transform(center, scale, cv::Size(INPUT_W, INPUT_H));

    cv::Mat crop;
    cv::warpAffine(bgr, crop, trans, cv::Size(INPUT_W, INPUT_H), cv::INTER_LINEAR);
    cv::cvtColor(crop, crop, cv::COLOR_BGR2RGB);

    // convert to float and normalize with mean/std (same as ONNX path)
    crop.convertTo(crop, CV_32F);
    const std::array<float,3> mean = {123.675f, 116.28f, 103.53f};
    const std::array<float,3> stds = {58.395f, 57.12f, 57.375f};
    std::vector<cv::Mat> ch(3);
    cv::split(crop, ch);
    for (int i = 0; i < 3; ++i) {
        ch[i] = (ch[i] - mean[i]) / stds[i];
    }
    cv::merge(ch, crop); // still float32, HxWx3

    // pack to fp16 NHWC
    input.resize(static_cast<size_t>(crop.total() * crop.channels()));
    float* fptr = reinterpret_cast<float*>(crop.data);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = f32_to_f16(fptr[i]);
    }
    return true;
}

// Decode SimCC outputs. RKNN may return either two tensors (simcc_x, simcc_y)
// or a single concatenated tensor. We keep the lengths from the original
// RTMPose configuration instead of assuming equal halves.
inline void simcc_decode_two(const float* simcc_x, const float* simcc_y,
                             int K, int len_x, int len_y,
                             std::vector<cv::Point2f>& coords,
                             std::vector<float>& scores) {
    if (K <= 0 || len_x <= 0 || len_y <= 0) return;
    coords.resize(K);
    scores.resize(K);

    auto decode_axis = [](const float* start, int len) {
        int best = 0;
        float bestv = start[0];
        for (int i = 1; i < len; ++i) {
            if (start[i] > bestv) {
                bestv = start[i];
                best = i;
            }
        }
        // Treat output as log-prob or logit: convert to probability-like score.
        float score = std::exp(bestv);
        return std::pair<int, float>{best, score};
    };

    for (int k = 0; k < K; ++k) {
        auto [ix, sx] = decode_axis(simcc_x + k * len_x, len_x);
        auto [iy, sy] = decode_axis(simcc_y + k * len_y, len_y);
        coords[k] = cv::Point2f(ix / SIMCC_SPLIT, iy / SIMCC_SPLIT);
        scores[k] = std::min(sx, sy);
    }
}

inline void simcc_decode_concat(const float* simcc, int K, int len_x, int len_y,
                                std::vector<cv::Point2f>& coords,
                                std::vector<float>& scores) {
    int stride = len_x + len_y;
    if (K <= 0 || stride <= 0) return;
    coords.resize(K);
    scores.resize(K);

    auto decode_axis = [](const float* start, int len) {
        int best = 0;
        float bestv = start[0];
        for (int i = 1; i < len; ++i) {
            if (start[i] > bestv) {
                bestv = start[i];
                best = i;
            }
        }
        float score = std::exp(bestv);
        return std::pair<int, float>{best, score};
    };

    for (int k = 0; k < K; ++k) {
        const float* base = simcc + k * stride;
        auto [ix, sx] = decode_axis(base, len_x);
        auto [iy, sy] = decode_axis(base + len_x, len_y);
        coords[k] = cv::Point2f(ix / SIMCC_SPLIT, iy / SIMCC_SPLIT);
        scores[k] = std::min(sx, sy);
    }
}

// Project decoded coords back using inverse affine; drop low scores as NaN.
inline void project_keypoints(std::vector<cv::Point2f>& coords,
                              const std::vector<float>& scores,
                              const cv::Mat& inv_trans,
                              float thresh) {
    for (size_t k = 0; k < coords.size(); ++k) {
        float s = (k < scores.size()) ? scores[k] : 0.f;
        if (s < thresh) {
            coords[k] = cv::Point2f(std::numeric_limits<float>::quiet_NaN(),
                                    std::numeric_limits<float>::quiet_NaN());
            continue;
        }
        cv::Vec3d p(coords[k].x, coords[k].y, 1.0);
        cv::Mat res = inv_trans * cv::Mat(p);
        coords[k] = cv::Point2f(static_cast<float>(res.at<double>(0,0)),
                                static_cast<float>(res.at<double>(1,0)));
    }
}

} // namespace rtm_rknn
