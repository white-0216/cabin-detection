#include "config_env.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <string>

bool read_env_bool(const char* key, bool default_v) {
    const char* v = std::getenv(key);
    if (!v || !*v) return default_v;
    std::string s(v);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (s == "1" || s == "true" || s == "yes" || s == "on") return true;
    if (s == "0" || s == "false" || s == "no" || s == "off") return false;
    return default_v;
}

float read_env_float(const char* key, float default_v) {
    const char* v = std::getenv(key);
    if (!v || !*v) return default_v;
    try {
        return std::stof(v);
    } catch (...) {
        return default_v;
    }
}

int read_env_int(const char* key, int default_v) {
    const char* v = std::getenv(key);
    if (!v || !*v) return default_v;
    try {
        return std::stoi(v);
    } catch (...) {
        return default_v;
    }
}

bool parse_norm_rect_env(const char* key, cv::Rect2f& out_rect) {
    const char* v = std::getenv(key);
    if (!v || !*v) return false;
    float x1 = 0.f;
    float y1 = 0.f;
    float x2 = 0.f;
    float y2 = 0.f;
    if (std::sscanf(v, "%f,%f,%f,%f", &x1, &y1, &x2, &y2) != 4) {
        return false;
    }
    if (!(x2 > x1 && y2 > y1)) {
        return false;
    }
    x1 = std::clamp(x1, 0.f, 1.f);
    y1 = std::clamp(y1, 0.f, 1.f);
    x2 = std::clamp(x2, 0.f, 1.f);
    y2 = std::clamp(y2, 0.f, 1.f);
    if (!(x2 > x1 && y2 > y1)) {
        return false;
    }
    out_rect = cv::Rect2f(x1, y1, x2 - x1, y2 - y1);
    return true;
}

bool parse_norm_polygon_env(const char* key, std::vector<cv::Point2f>& out_poly) {
    out_poly.clear();
    const char* v = std::getenv(key);
    if (!v || !*v) return false;

    std::stringstream ss(v);
    std::string token;
    std::vector<float> values;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) return false;
        try {
            values.push_back(std::stof(token));
        } catch (...) {
            return false;
        }
    }
    if (values.size() < 6 || (values.size() % 2) != 0) {
        return false;
    }

    out_poly.reserve(values.size() / 2);
    for (size_t i = 0; i + 1 < values.size(); i += 2) {
        out_poly.emplace_back(std::clamp(values[i], 0.f, 1.f),
                              std::clamp(values[i + 1], 0.f, 1.f));
    }
    return out_poly.size() >= 3;
}

std::vector<cv::Point2f> sanitize_norm_polygon(const std::vector<cv::Point2f>& poly) {
    std::vector<cv::Point2f> out;
    out.reserve(poly.size());
    for (const auto& p : poly) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) continue;
        out.emplace_back(std::clamp(p.x, 0.f, 1.f), std::clamp(p.y, 0.f, 1.f));
    }
    return out;
}

std::vector<cv::Point2f> rect_to_polygon_norm(const cv::Rect2f& rect) {
    return {
        cv::Point2f(rect.x, rect.y),
        cv::Point2f(rect.x + rect.width, rect.y),
        cv::Point2f(rect.x + rect.width, rect.y + rect.height),
        cv::Point2f(rect.x, rect.y + rect.height)
    };
}

std::vector<cv::Point2f> rect_to_polygon_image(const cv::Rect& rect) {
    return {
        cv::Point2f(static_cast<float>(rect.x), static_cast<float>(rect.y)),
        cv::Point2f(static_cast<float>(rect.x + rect.width), static_cast<float>(rect.y)),
        cv::Point2f(static_cast<float>(rect.x + rect.width), static_cast<float>(rect.y + rect.height)),
        cv::Point2f(static_cast<float>(rect.x), static_cast<float>(rect.y + rect.height))
    };
}
