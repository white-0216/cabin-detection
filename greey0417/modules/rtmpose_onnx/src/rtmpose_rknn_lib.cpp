#include "rtmpose_rknn.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <thread>
// unset LITE_MONO_RKNN_RUN_RETRY RTMPOSE_RKNN_RUN_RETRY
// LITE_MONO_STABLE_MODE=1 \
// LITE_MONO_RKNN_CORE_MASK=0 \
// RTMPOSE_RKNN_CORE_MASK=1 \
// DMS_RKNN_DISABLE_FACE_WORKER=1 \
// DMS_RKNN_DISABLE_FRONT_PARALLEL=1 \
// DMS_RKNN_WAIT_TIMEOUT_MS=5000 \
// DMS_LOG_LEVEL=3 \


namespace {

int read_env_int_local(const char* key, int default_v)
{
    const char* v = std::getenv(key);
    if (!v || !*v) return default_v;
    try {
        return std::stoi(v);
    } catch (...) {
        return default_v;
    }
}

rknn_core_mask pose_core_mask_from_env()
{
    const char* v = std::getenv("RTMPOSE_RKNN_CORE_MASK");
    if (!v || !*v) return RKNN_NPU_CORE_1;
    const std::string s(v);
    if (s == "auto") return RKNN_NPU_CORE_AUTO;
    if (s == "0") return RKNN_NPU_CORE_0;
    if (s == "1") return RKNN_NPU_CORE_1;
    if (s == "2") return RKNN_NPU_CORE_2;
    if (s == "0_1") return RKNN_NPU_CORE_0_1;
    if (s == "0_1_2" || s == "all") return RKNN_NPU_CORE_0_1_2;
    return RKNN_NPU_CORE_1;
}

void try_set_pose_core_mask(rknn_context ctx)
{
    const rknn_core_mask preferred = pose_core_mask_from_env();
    int ret = rknn_set_core_mask(ctx, preferred);
    if (ret == RKNN_SUCC) return;

    std::cerr << "rknn_set_core_mask failed: " << ret
              << ", fallback from preferred mask" << std::endl;

    const std::array<rknn_core_mask, 3> fallbacks = {
        RKNN_NPU_CORE_1,
        RKNN_NPU_CORE_0,
        RKNN_NPU_CORE_AUTO,
    };
    for (rknn_core_mask mask : fallbacks) {
        if (mask == preferred) continue;
        ret = rknn_set_core_mask(ctx, mask);
        if (ret == RKNN_SUCC) {
            std::cerr << "rknn_set_core_mask fallback succeeded" << std::endl;
            return;
        }
    }
}

int rknn_run_with_retry(rknn_context ctx, int attempts, int sleep_ms)
{
    attempts = std::max(1, attempts);
    sleep_ms = std::max(0, sleep_ms);
    int ret = RKNN_ERR_FAIL;
    for (int attempt = 0; attempt < attempts; ++attempt) {
        ret = rknn_run(ctx, nullptr);
        if (ret == RKNN_SUCC) return ret;
        if (attempt + 1 < attempts) {
            std::cerr << "rknn_run failed attempt " << (attempt + 1)
                      << "/" << attempts << ": " << ret
                      << ", retry after " << sleep_ms << " ms" << std::endl;
            if (sleep_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
            }
        }
    }
    return ret;
}

std::string compact_json(std::string s)
{
    s.erase(std::remove_if(s.begin(), s.end(),
                           [](unsigned char c) { return std::isspace(c) != 0; }),
            s.end());
    return s;
}

bool detect_use_imagenet_norm_from_pipeline(const std::string& modelPath,
                                            bool& useNorm)
{
    namespace fs = std::filesystem;
    fs::path cfg = fs::path(modelPath).parent_path() / "pipeline.json";
    if (!fs::exists(cfg)) return false;

    std::ifstream f(cfg);
    if (!f) return false;
    std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::string s = compact_json(raw);

    const bool has_norm = (s.find("\"type\":\"Normalize\"") != std::string::npos);
    const bool to_float_false = (s.find("\"to_float\":false") != std::string::npos);
    const bool mean_zero = (s.find("\"mean\":[0,0,0]") != std::string::npos);
    const bool std_one = (s.find("\"std\":[1,1,1]") != std::string::npos);
    const bool has_imagenet = (s.find("123.675") != std::string::npos) &&
                              (s.find("116.28") != std::string::npos) &&
                              (s.find("103.53") != std::string::npos) &&
                              (s.find("58.395") != std::string::npos);

    if (has_norm && to_float_false && mean_zero && std_one) {
        useNorm = false;
        return true;
    }
    if (has_norm && has_imagenet) {
        useNorm = true;
        return true;
    }
    return false;
}

} // namespace

RTMPoseRKNN::RTMPoseRKNN()
{
}

RTMPoseRKNN::~RTMPoseRKNN()
{
    release();
}

void RTMPoseRKNN::release()
{
    if (model_loaded_) {
        rknn_destroy(ctx_);
        ctx_ = 0;
        model_loaded_ = false;
    }
}

bool RTMPoseRKNN::loadModel(const std::string& modelPath)
{
    release();
    use_imagenet_norm_ = false;

    int ret = rknn_init(&ctx_, (void*)modelPath.c_str(), 0, 0, nullptr);
    if (ret != RKNN_SUCC) {
        std::vector<uint8_t> model_buf;
        {
            std::ifstream f(modelPath, std::ios::binary);
            if (!f) {
                std::cerr << "read model failed: " << modelPath << std::endl;
                return false;
            }
            f.seekg(0, std::ios::end);
            std::streamsize sz = f.tellg();
            f.seekg(0, std::ios::beg);
            if (sz <= 0) {
                std::cerr << "read model failed: size=" << sz << std::endl;
                return false;
            }
            model_buf.resize(static_cast<size_t>(sz));
            if (!f.read(reinterpret_cast<char*>(model_buf.data()), sz)) {
                std::cerr << "read model failed" << std::endl;
                return false;
            }
        }

        ret = rknn_init(&ctx_, model_buf.data(),
                        static_cast<uint32_t>(model_buf.size()),
                        0, nullptr);
        if (ret != RKNN_SUCC) {
            std::cerr << "rknn_init failed: " << ret << std::endl;
            return false;
        }
    }

    if (!queryModelInfo()) {
        release();
        return false;
    }

    try_set_pose_core_mask(ctx_);

    if (const char* env = std::getenv("RTMPOSE_RKNN_USE_IMAGENET_NORM")) {
        use_imagenet_norm_ = (std::string(env) != "0");
    } else {
        bool detected = detect_use_imagenet_norm_from_pipeline(modelPath, use_imagenet_norm_);
        if (!detected) {
            // Default to raw RGB 0-255 path when pipeline.json is missing/unknown.
            use_imagenet_norm_ = false;
        }
    }

    model_loaded_ = true;
    return true;
}

bool RTMPoseRKNN::queryModelInfo()
{
    rknn_input_output_num io_num;
    std::memset(&io_num, 0, sizeof(io_num));
    int ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC || io_num.n_input < 1 || io_num.n_output < 2) {
        std::cerr << "rknn_query in/out num failed: " << ret << std::endl;
        return false;
    }

    std::memset(&input_attr_, 0, sizeof(input_attr_));
    input_attr_.index = 0;
    ret = rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attr_, sizeof(input_attr_));
    if (ret != RKNN_SUCC) {
        std::cerr << "rknn_query input attr failed: " << ret << std::endl;
        return false;
    }

    if (input_attr_.n_dims == 3) {
        input_h_ = static_cast<int>(input_attr_.dims[1]);
        input_w_ = static_cast<int>(input_attr_.dims[2]);
    } else if (input_attr_.n_dims >= 4) {
        if (input_attr_.fmt == RKNN_TENSOR_NHWC) {
            input_h_ = static_cast<int>(input_attr_.dims[1]);
            input_w_ = static_cast<int>(input_attr_.dims[2]);
        } else {
            input_h_ = static_cast<int>(input_attr_.dims[2]);
            input_w_ = static_cast<int>(input_attr_.dims[3]);
        }
    } else {
        std::cerr << "Unexpected input dims: " << input_attr_.n_dims << std::endl;
        return false;
    }

    meta_.input_shape = cv::Size(input_w_, input_h_);

    out_x_index_ = 0;
    out_y_index_ = 1;
    std::vector<rknn_tensor_attr> outs(io_num.n_output);
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        std::memset(&outs[i], 0, sizeof(rknn_tensor_attr));
        outs[i].index = i;
        ret = rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &outs[i], sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            std::cerr << "rknn_query output attr failed: " << ret << std::endl;
            return false;
        }
        std::string name(outs[i].name);
        if (name.find("simcc_x") != std::string::npos) {
            out_x_index_ = static_cast<int>(i);
            output_attr_x_ = outs[i];
        } else if (name.find("simcc_y") != std::string::npos) {
            out_y_index_ = static_cast<int>(i);
            output_attr_y_ = outs[i];
        }
    }

    if (output_attr_x_.n_dims == 0 || output_attr_y_.n_dims == 0) {
        if (io_num.n_output >= 2) {
            output_attr_x_ = outs[0];
            output_attr_y_ = outs[1];
            out_x_index_ = 0;
            out_y_index_ = 1;
        } else {
            std::cerr << "Not enough outputs for simcc." << std::endl;
            return false;
        }
    }

    if (output_attr_x_.n_dims >= 2) {
        meta_.joint_num = static_cast<int>(output_attr_x_.dims[1]);
    }

    return true;
}

cv::Mat RTMPoseRKNN::dataPreprocess(const cv::Mat& image, const std::vector<float>& bbox)
{
    meta_.ori_shape = image.size();
    if (meta_.input_shape.width <= 0 || meta_.input_shape.height <= 0) {
        meta_.input_shape = cv::Size(192, 256);
    }

    float x1 = bbox[0], y1 = bbox[1], x2 = bbox[2], y2 = bbox[3];
    float bbox_w = x2 - x1;
    float bbox_h = y2 - y1;

    float center_x = x1 + bbox_w / 2.0f;
    float center_y = y1 + bbox_h / 2.0f;
    meta_.center = cv::Point2f(center_x, center_y);

    float pad_w = bbox_w * meta_.padding;
    float pad_h = bbox_h * meta_.padding;
    float ratio = std::max(pad_w / meta_.input_shape.width,
                           pad_h / meta_.input_shape.height) * 200.0f;
    float trans_ratio = 200.0f / ratio;
    meta_.ratio = trans_ratio;

    cv::Mat affine_mat = cv::getRotationMatrix2D(meta_.center, 0.0, trans_ratio);
    affine_mat.at<double>(0, 2) += meta_.input_shape.width * 0.5 - center_x;
    affine_mat.at<double>(1, 2) += meta_.input_shape.height * 0.5 - center_y;

    cv::Mat affine_img;
    cv::warpAffine(image, affine_img, affine_mat, meta_.input_shape,
                   cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    if (meta_.to_rgb) {
        cv::cvtColor(affine_img, affine_img, cv::COLOR_BGR2RGB);
    }

    affine_img.convertTo(affine_img, CV_32F);
    if (!use_imagenet_norm_) {
        return affine_img;
    }

    std::vector<float> mean = {123.675f, 116.28f, 103.53f};
    std::vector<float> std = {58.395f, 57.12f, 57.375f};

    std::vector<cv::Mat> channels(3);
    cv::split(affine_img, channels);
    for (size_t i = 0; i < 3; ++i) {
        channels[i] = (channels[i] - mean[i]) / std[i];
    }
    cv::Mat norm_image;
    cv::merge(channels, norm_image);
    return norm_image;
}

int RTMPoseRKNN::getSimccLength(const rknn_tensor_attr& attr, int jointNum) const
{
    if (attr.n_dims >= 3) {
        int d1 = static_cast<int>(attr.dims[1]);
        int d2 = static_cast<int>(attr.dims[2]);
        if (jointNum > 0) {
            if (d1 == jointNum && d2 > 0) return d2;
            if (d2 == jointNum && d1 > 0) return d1;
        }
        return d2 > 0 ? d2 : d1;
    }
    if (attr.n_dims == 2) {
        int d0 = static_cast<int>(attr.dims[0]);
        int d1 = static_cast<int>(attr.dims[1]);
        if (jointNum > 0) {
            if (d0 == jointNum && d1 > 0) return d1;
            if (d1 == jointNum && d0 > 0) return d0;
        }
        return d1 > 0 ? d1 : d0;
    }
    if (attr.n_dims == 1 && jointNum > 0) {
        return static_cast<int>(attr.dims[0]) / jointNum;
    }
    return 0;
}

std::vector<cv::Point2f> RTMPoseRKNN::infer(const cv::Mat& image, const std::vector<float>& bbox,
                                            float keypointThreshold)
{
    std::vector<cv::Point2f> keypoints;
    if (!model_loaded_ || bbox.size() < 4) {
        return keypoints;
    }

    cv::Mat pre_image = dataPreprocess(image, bbox);
    if (pre_image.empty()) {
        return keypoints;
    }
    if (!pre_image.isContinuous()) {
        pre_image = pre_image.clone();
    }

    bool use_nhwc = (input_attr_.fmt == RKNN_TENSOR_NHWC);
    if (input_attr_.fmt != RKNN_TENSOR_NHWC && input_attr_.fmt != RKNN_TENSOR_NCHW) {
        use_nhwc = true;
    }

    const size_t elem_count = pre_image.total() * pre_image.channels();
    std::vector<float> input_data(elem_count);
    if (use_nhwc) {
        std::memcpy(input_data.data(), pre_image.ptr<float>(0),
                    elem_count * sizeof(float));
    } else {
        std::vector<cv::Mat> input_channels(3);
        cv::split(pre_image, input_channels);
        const size_t plane = pre_image.total();
        for (int i = 0; i < 3; ++i) {
            std::memcpy(input_data.data() + static_cast<size_t>(i) * plane,
                        input_channels[i].ptr<float>(0),
                        plane * sizeof(float));
        }
    }

    bool use_uint8_input = !use_imagenet_norm_;
    if (const char* env = std::getenv("RTMPOSE_RKNN_FORCE_UINT8")) {
        use_uint8_input = (std::string(env) != "0");
    }

    std::vector<uint8_t> input_u8;
    rknn_input in;
    std::memset(&in, 0, sizeof(in));
    in.index = 0;
    in.fmt = use_nhwc ? RKNN_TENSOR_NHWC : RKNN_TENSOR_NCHW;
    if (use_uint8_input) {
        input_u8.resize(elem_count);
        for (size_t i = 0; i < elem_count; ++i) {
            float v = std::round(std::min(255.0f, std::max(0.0f, input_data[i])));
            input_u8[i] = static_cast<uint8_t>(v);
        }
        in.type = RKNN_TENSOR_UINT8;
        in.size = static_cast<uint32_t>(input_u8.size() * sizeof(uint8_t));
        in.buf = input_u8.data();
    } else {
        in.type = RKNN_TENSOR_FLOAT32;
        in.size = static_cast<uint32_t>(input_data.size() * sizeof(float));
        in.buf = input_data.data();
    }

    int ret = rknn_inputs_set(ctx_, 1, &in);
    if (ret != RKNN_SUCC) {
        std::cerr << "rknn_inputs_set failed: " << ret << std::endl;
        return keypoints;
    }

    ret = rknn_run_with_retry(ctx_,
                              read_env_int_local("RTMPOSE_RKNN_RUN_RETRY", 1),
                              read_env_int_local("RTMPOSE_RKNN_RETRY_SLEEP_MS", 2));
    if (ret != RKNN_SUCC) {
        std::cerr << "rknn_run failed: " << ret << std::endl;
        release();
        return keypoints;
    }

    rknn_output outputs[2];
    std::memset(outputs, 0, sizeof(outputs));
    outputs[0].index = out_x_index_;
    outputs[0].want_float = 1;
    outputs[1].index = out_y_index_;
    outputs[1].want_float = 1;

    ret = rknn_outputs_get(ctx_, 2, outputs, nullptr);
    if (ret != RKNN_SUCC) {
        std::cerr << "rknn_outputs_get failed: " << ret << std::endl;
        release();
        return keypoints;
    }

    const float* simcc_x = reinterpret_cast<const float*>(outputs[0].buf);
    const float* simcc_y = reinterpret_cast<const float*>(outputs[1].buf);
    int joint_num = meta_.joint_num;
    int extend_width = getSimccLength(output_attr_x_, joint_num);
    int extend_height = getSimccLength(output_attr_y_, joint_num);

    if (joint_num <= 0 || extend_width <= 0 || extend_height <= 0) {
        rknn_outputs_release(ctx_, 2, outputs);
        return keypoints;
    }

    keypoints.assign(
        joint_num,
        cv::Point2f(std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::quiet_NaN()));

    for (int i = 0; i < joint_num; ++i) {
        auto x_iter = std::max_element(simcc_x + i * extend_width,
                                       simcc_x + i * extend_width + extend_width);
        int max_x_pos = static_cast<int>(std::distance(simcc_x + i * extend_width, x_iter));
        int pose_x = max_x_pos / meta_.simcc_split_ratio;
        float score_x = *x_iter;

        auto y_iter = std::max_element(simcc_y + i * extend_height,
                                       simcc_y + i * extend_height + extend_height);
        int max_y_pos = static_cast<int>(std::distance(simcc_y + i * extend_height, y_iter));
        int pose_y = max_y_pos / meta_.simcc_split_ratio;
        float score_y = *y_iter;

        float score = std::min(score_x, score_y);
        if (score > keypointThreshold) {
            cv::Point2f pt;
            pt.x = pose_x * 1.0f / meta_.ratio + meta_.center.x
                - meta_.input_shape.width * 0.5f / meta_.ratio;
            pt.y = pose_y * 1.0f / meta_.ratio + meta_.center.y
                - meta_.input_shape.height * 0.5f / meta_.ratio;
            keypoints[i] = pt;
        }
    }

    rknn_outputs_release(ctx_, 2, outputs);
    return keypoints;
}

void RTMPoseRKNN::drawPoseResults(cv::Mat& image,
                                  const std::vector<std::vector<cv::Point2f>>& allKeypoints)
{
    std::vector<std::pair<int, int>> skeleton_links = {
        {15, 13}, {13, 11}, {16, 14}, {14, 12}, {11, 12},
        {5, 11}, {6, 12}, {5, 6}, {5, 7}, {6, 8}, {7, 9},
        {8, 10}, {1, 2}, {0, 1}, {0, 2}, {1, 3}, {2, 4}, {3, 5}, {4, 6}
    };

    for (const auto& keypoint : allKeypoints) {
        for (size_t i = 0; i < keypoint.size(); ++i) {
            if (!std::isfinite(keypoint[i].x) || !std::isfinite(keypoint[i].y)) continue;
            if (i < KEYPOINT_COLORS.size()) {
                const auto& color = KEYPOINT_COLORS[i];
                cv::circle(image, keypoint[i], 3, cv::Scalar(color[2], color[1], color[0]), -1);
            }
        }

        for (size_t j = 0; j < skeleton_links.size(); ++j) {
            const auto& link = skeleton_links[j];
            if (link.first < static_cast<int>(keypoint.size()) &&
                link.second < static_cast<int>(keypoint.size()) &&
                std::isfinite(keypoint[link.first].x) && std::isfinite(keypoint[link.first].y) &&
                std::isfinite(keypoint[link.second].x) && std::isfinite(keypoint[link.second].y) &&
                j < SKELETON_LINK_COLORS.size()) {
                const auto& color = SKELETON_LINK_COLORS[j];
                cv::line(image, keypoint[link.first], keypoint[link.second],
                         cv::Scalar(color[2], color[1], color[0]), 1.5);
            }
        }
    }
}

bool RTMPoseRKNN::savePoseResult(const cv::Mat& poseImage, const std::string& poseOutPath)
{
    if (poseImage.empty()) {
        std::cerr << "Error: No image data to save!" << std::endl;
        return false;
    }
    if (!std::filesystem::exists(std::filesystem::path(poseOutPath).parent_path())) {
        std::cerr << "Error: Save pose path does not exist!" << std::endl;
        return false;
    }
    return cv::imwrite(poseOutPath, poseImage);
}
