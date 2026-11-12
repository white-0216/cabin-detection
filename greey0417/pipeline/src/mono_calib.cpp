#include "mono_calib.h"

#include <cmath>
#include <iostream>

bool load_mono_calib(const std::string& path, float& scale, float& shift) {
    cv::FileStorage fs(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_AUTO);
    if (!fs.isOpened()) {
        std::cerr << "[mono_calib] failed to open " << path << std::endl;
        return false;
    }
    cv::FileNode s_node = fs["scale"];
    cv::FileNode t_node = fs["shift"];
    if (s_node.empty() || t_node.empty()) {
        std::cerr << "[mono_calib] scale/shift not found in " << path << std::endl;
        return false;
    }
    scale = static_cast<float>((double)s_node);
    shift = static_cast<float>((double)t_node);
    return std::isfinite(scale) && std::isfinite(shift);
}

bool compute_scale_shift_single(const cv::Mat& depth_est, const cv::Mat& depth_meas,
                                float& scale, float& shift) {
    if (depth_est.empty() || depth_meas.empty()) return false;
    if (depth_est.size() != depth_meas.size()) return false;
    cv::Mat est_f, meas_f;
    if (depth_est.type() != CV_32F) depth_est.convertTo(est_f, CV_32F);
    else est_f = depth_est;
    if (depth_meas.type() != CV_32F) depth_meas.convertTo(meas_f, CV_32F);
    else meas_f = depth_meas;

    cv::Mat mask = (meas_f > 0) & cv::checkRange(meas_f, true);
    if (cv::countNonZero(mask) == 0) return false;

    // Flatten for efficiency
    cv::Mat e = est_f.reshape(1, 1);
    cv::Mat m = meas_f.reshape(1, 1);
    cv::Mat mk = mask.reshape(1, 1);

    // only keep valid
    cv::Mat e_valid, m_valid;
    e.copyTo(e_valid, mk);
    m.copyTo(m_valid, mk);

    // MiDaS linear least squares:
    // scale = (sum(m)*sum(e*m) - sum(e)*sum(m*m)) / det
    // shift = (-sum(e)*sum(e*m) + sum(e*e)*sum(m)) / det
    double a00 = cv::sum(e_valid.mul(e_valid))[0];
    double a01 = cv::sum(e_valid)[0];
    double a11 = cv::countNonZero(mk);
    double b0 = cv::sum(e_valid.mul(m_valid))[0];
    double b1 = cv::sum(m_valid)[0];
    double det = a00 * a11 - a01 * a01;
    if (std::fabs(det) < 1e-9) return false;

    scale = static_cast<float>((a11 * b0 - a01 * b1) / det);
    shift = static_cast<float>((-a01 * b0 + a00 * b1) / det);
    return std::isfinite(scale) && std::isfinite(shift);
}

bool calibrate_depth(const cv::Mat& depth_est, const cv::Mat& depth_meas,
                     const std::string& calib_path,
                     cv::Mat& depth_out, float& used_scale, float& used_shift) {
    if (depth_est.empty()) return false;
    used_scale = 1.f;
    used_shift = 0.f;

    bool calib_ok = false;
    if (!calib_path.empty()) {
        calib_ok = load_mono_calib(calib_path, used_scale, used_shift);
    }
    if (!calib_ok && !depth_meas.empty()) {
        calib_ok = compute_scale_shift_single(depth_est, depth_meas, used_scale, used_shift);
    }
    // even if calib fails, we still output unscaled depth_est with default 1/0
    depth_out = depth_est * used_scale + used_shift;
    return true;
}

bool save_mono_calib(const std::string& path, float scale, float shift) {
    cv::FileStorage fs(path, cv::FileStorage::WRITE | cv::FileStorage::FORMAT_AUTO);
    if (!fs.isOpened()) {
        std::cerr << "[mono_calib] cannot write " << path << std::endl;
        return false;
    }
    fs << "scale" << scale;
    fs << "shift" << shift;
    return true;
}
