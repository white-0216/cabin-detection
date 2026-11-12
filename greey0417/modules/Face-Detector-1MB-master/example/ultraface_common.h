#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/opencv.hpp>

namespace ultraface {

constexpr float kImageMean = 127.0f;
constexpr float kImageStd = 128.0f;
constexpr float kCenterVariance = 0.1f;
constexpr float kSizeVariance = 0.2f;
constexpr int kNumClasses = 2;  // background + face

static constexpr int kMinBoxesData[4][3] = {
    {10, 16, 24},
    {32, 48, -1},
    {64, 96, -1},
    {128, 192, 256},
};
static constexpr int kMinBoxCounts[4] = {3, 2, 2, 3};
static constexpr int kStrides[4] = {8, 16, 32, 64};

struct Detection {
    cv::Rect box;
    int label_id{1};
    float score{0.0f};
};

inline bool ParseInputSize(const std::string& text, int& out_w, int& out_h) {
    size_t comma = text.find(',');
    if (comma == std::string::npos) return false;
    try {
        out_w = std::stoi(text.substr(0, comma));
        out_h = std::stoi(text.substr(comma + 1));
    } catch (...) {
        return false;
    }
    return out_w > 0 && out_h > 0;
}

inline std::string ToLower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

inline std::vector<std::string> LoadClassNames(const std::string& path) {
    std::vector<std::string> names{"background", "face"};
    if (path.empty()) return names;

    std::ifstream f(path);
    if (!f) return names;

    names.clear();
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (!line.empty()) names.push_back(line);
    }
    if (names.empty()) {
        names = {"background", "face"};
    }
    return names;
}

inline std::vector<cv::Vec4f> GeneratePriors(int input_w, int input_h) {
    std::vector<cv::Vec4f> priors;
    priors.reserve(5000);

    for (int scale_idx = 0; scale_idx < 4; ++scale_idx) {
        const int stride = kStrides[scale_idx];
        const int fm_w = static_cast<int>(std::ceil(static_cast<float>(input_w) / stride));
        const int fm_h = static_cast<int>(std::ceil(static_cast<float>(input_h) / stride));
        const float scale_w = static_cast<float>(input_w) / stride;
        const float scale_h = static_cast<float>(input_h) / stride;

        for (int y = 0; y < fm_h; ++y) {
            for (int x = 0; x < fm_w; ++x) {
                const float x_center = (x + 0.5f) / scale_w;
                const float y_center = (y + 0.5f) / scale_h;
                for (int k = 0; k < kMinBoxCounts[scale_idx]; ++k) {
                    const int min_box = kMinBoxesData[scale_idx][k];
                    priors.emplace_back(
                        std::clamp(x_center, 0.0f, 1.0f),
                        std::clamp(y_center, 0.0f, 1.0f),
                        std::clamp(static_cast<float>(min_box) / input_w, 0.0f, 1.0f),
                        std::clamp(static_cast<float>(min_box) / input_h, 0.0f, 1.0f));
                }
            }
        }
    }
    return priors;
}

inline cv::Mat PreprocessOnnx(const cv::Mat& image_bgr, int input_w, int input_h) {
    return cv::dnn::blobFromImage(
        image_bgr,
        1.0 / kImageStd,
        cv::Size(input_w, input_h),
        cv::Scalar(kImageMean, kImageMean, kImageMean),
        true,
        false,
        CV_32F);
}

inline std::vector<uint8_t> PreprocessRknnU8(const cv::Mat& image_bgr,
                                             int input_w,
                                             int input_h,
                                             bool use_nhwc) {
    cv::Mat resized_rgb;
    cv::resize(image_bgr, resized_rgb, cv::Size(input_w, input_h), 0, 0, cv::INTER_LINEAR);
    cv::cvtColor(resized_rgb, resized_rgb, cv::COLOR_BGR2RGB);

    if (use_nhwc) {
        if (!resized_rgb.isContinuous()) resized_rgb = resized_rgb.clone();
        const uint8_t* ptr = resized_rgb.ptr<uint8_t>(0);
        return std::vector<uint8_t>(ptr, ptr + resized_rgb.total() * resized_rgb.channels());
    }

    std::vector<cv::Mat> channels(3);
    cv::split(resized_rgb, channels);
    std::vector<uint8_t> out(static_cast<size_t>(input_w) * input_h * 3);
    size_t offset = 0;
    for (const auto& ch : channels) {
        std::memcpy(out.data() + offset, ch.ptr<uint8_t>(0), ch.total() * sizeof(uint8_t));
        offset += ch.total();
    }
    return out;
}

inline std::vector<float> PreprocessRknnF32(const cv::Mat& image_bgr,
                                            int input_w,
                                            int input_h,
                                            bool use_nhwc) {
    cv::Mat blob = PreprocessOnnx(image_bgr, input_w, input_h);
    const size_t plane = static_cast<size_t>(input_w) * input_h;
    std::vector<float> out(plane * 3);
    const float* blob_ptr = reinterpret_cast<const float*>(blob.ptr<float>(0));

    if (!use_nhwc) {
        std::memcpy(out.data(), blob_ptr, out.size() * sizeof(float));
        return out;
    }

    for (size_t i = 0; i < plane; ++i) {
        out[i * 3 + 0] = blob_ptr[i];
        out[i * 3 + 1] = blob_ptr[plane + i];
        out[i * 3 + 2] = blob_ptr[plane * 2 + i];
    }
    return out;
}

inline std::vector<int64_t> SqueezeDims(std::vector<int64_t> dims) {
    while (dims.size() > 2 && !dims.empty() && dims.front() == 1) {
        dims.erase(dims.begin());
    }
    while (dims.size() > 2 && !dims.empty() && dims.back() == 1) {
        dims.pop_back();
    }
    return dims;
}

inline bool NormalizeOutputLayout(const std::vector<int64_t>& raw_dims,
                                  const float* data,
                                  size_t num_priors,
                                  int channel_dim,
                                  std::vector<float>& out) {
    std::vector<int64_t> dims = SqueezeDims(raw_dims);
    const size_t total = num_priors * static_cast<size_t>(channel_dim);

    if (dims.size() == 1 && static_cast<size_t>(dims[0]) == total) {
        out.assign(data, data + total);
        return true;
    }

    if (dims.size() == 2) {
        if (static_cast<size_t>(dims[0]) == num_priors && dims[1] == channel_dim) {
            out.assign(data, data + total);
            return true;
        }
        if (dims[0] == channel_dim && static_cast<size_t>(dims[1]) == num_priors) {
            out.resize(total);
            for (size_t i = 0; i < num_priors; ++i) {
                for (int c = 0; c < channel_dim; ++c) {
                    out[i * channel_dim + c] = data[c * num_priors + i];
                }
            }
            return true;
        }
    }

    return false;
}

inline std::vector<cv::Vec4f> DecodeBoxes(const std::vector<float>& raw_boxes,
                                          const std::vector<cv::Vec4f>& priors) {
    const size_t num_priors = priors.size();
    std::vector<cv::Vec4f> decoded(num_priors);
    for (size_t i = 0; i < num_priors; ++i) {
        const float dx = raw_boxes[i * 4 + 0];
        const float dy = raw_boxes[i * 4 + 1];
        const float dw = raw_boxes[i * 4 + 2];
        const float dh = raw_boxes[i * 4 + 3];
        const cv::Vec4f& p = priors[i];

        const float cx = dx * kCenterVariance * p[2] + p[0];
        const float cy = dy * kCenterVariance * p[3] + p[1];
        const float w = std::exp(dw * kSizeVariance) * p[2];
        const float h = std::exp(dh * kSizeVariance) * p[3];

        decoded[i] = cv::Vec4f(
            std::clamp(cx - 0.5f * w, 0.0f, 1.0f),
            std::clamp(cy - 0.5f * h, 0.0f, 1.0f),
            std::clamp(cx + 0.5f * w, 0.0f, 1.0f),
            std::clamp(cy + 0.5f * h, 0.0f, 1.0f));
    }
    return decoded;
}

inline float IoU(const cv::Vec4f& a, const cv::Vec4f& b) {
    const float x1 = std::max(a[0], b[0]);
    const float y1 = std::max(a[1], b[1]);
    const float x2 = std::min(a[2], b[2]);
    const float y2 = std::min(a[3], b[3]);
    const float w = std::max(0.0f, x2 - x1);
    const float h = std::max(0.0f, y2 - y1);
    const float inter = w * h;
    const float area_a = std::max(0.0f, a[2] - a[0]) * std::max(0.0f, a[3] - a[1]);
    const float area_b = std::max(0.0f, b[2] - b[0]) * std::max(0.0f, b[3] - b[1]);
    const float denom = area_a + area_b - inter;
    return denom > 1e-6f ? inter / denom : 0.0f;
}

inline cv::Rect ToImageRect(const cv::Vec4f& box, int image_w, int image_h) {
    int x1 = static_cast<int>(std::floor(box[0] * image_w));
    int y1 = static_cast<int>(std::floor(box[1] * image_h));
    int x2 = static_cast<int>(std::ceil(box[2] * image_w));
    int y2 = static_cast<int>(std::ceil(box[3] * image_h));
    x1 = std::clamp(x1, 0, image_w - 1);
    y1 = std::clamp(y1, 0, image_h - 1);
    x2 = std::clamp(x2, 0, image_w - 1);
    y2 = std::clamp(y2, 0, image_h - 1);
    if (x2 < x1) std::swap(x1, x2);
    if (y2 < y1) std::swap(y1, y2);
    return cv::Rect(cv::Point(x1, y1), cv::Point(x2, y2));
}

inline std::vector<Detection> PredictDetections(const std::vector<float>& confidences,
                                                const std::vector<cv::Vec4f>& decoded_boxes,
                                                int image_w,
                                                int image_h,
                                                float prob_threshold,
                                                float iou_threshold,
                                                int top_k,
                                                int candidate_size) {
    const size_t num_priors = decoded_boxes.size();
    struct Candidate {
        cv::Vec4f box;
        int label_id;
        float score;
    };

    std::vector<Detection> detections;
    for (int class_index = 1; class_index < kNumClasses; ++class_index) {
        std::vector<Candidate> candidates;
        candidates.reserve(num_priors);
        for (size_t i = 0; i < num_priors; ++i) {
            const float score = confidences[i * kNumClasses + class_index];
            if (score <= prob_threshold) continue;
            candidates.push_back(Candidate{decoded_boxes[i], class_index, score});
        }
        if (candidates.empty()) continue;

        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            return a.score > b.score;
        });
        if (candidate_size > 0 && static_cast<int>(candidates.size()) > candidate_size) {
            candidates.resize(candidate_size);
        }

        std::vector<Candidate> picked;
        for (const auto& cand : candidates) {
            bool suppressed = false;
            for (const auto& kept : picked) {
                if (IoU(cand.box, kept.box) > iou_threshold) {
                    suppressed = true;
                    break;
                }
            }
            if (suppressed) continue;
            picked.push_back(cand);
            if (top_k > 0 && static_cast<int>(picked.size()) >= top_k) break;
        }

        for (const auto& cand : picked) {
            detections.push_back(Detection{
                ToImageRect(cand.box, image_w, image_h),
                cand.label_id,
                cand.score,
            });
        }
    }

    std::sort(detections.begin(), detections.end(), [](const Detection& a, const Detection& b) {
        return a.score > b.score;
    });
    return detections;
}

inline cv::Mat DrawDetections(const cv::Mat& image_bgr,
                              const std::vector<Detection>& detections,
                              const std::vector<std::string>& class_names) {
    cv::Mat annotated = image_bgr.clone();
    for (const auto& det : detections) {
        cv::rectangle(annotated, det.box, cv::Scalar(0, 255, 0), 2);
        std::string label = (det.label_id >= 0 && det.label_id < static_cast<int>(class_names.size()))
            ? class_names[det.label_id]
            : std::to_string(det.label_id);
        label += cv::format(": %.2f", det.score);
        cv::putText(annotated,
                    label,
                    cv::Point(det.box.x, std::max(20, det.box.y - 8)),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.5,
                    cv::Scalar(0, 255, 0),
                    1,
                    cv::LINE_AA);
    }
    return annotated;
}

}  // namespace ultraface
