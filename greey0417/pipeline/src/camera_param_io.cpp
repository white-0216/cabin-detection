#include "camera_param_io.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <fstream>
#include <sstream>
#include <vector>

namespace {

std::string trim(const std::string& s) {
    size_t begin = 0;
    while (begin < s.size() && std::isspace(static_cast<unsigned char>(s[begin]))) ++begin;
    size_t end = s.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    return s.substr(begin, end - begin);
}

std::string toLowerAscii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return s;
}

bool readNextValueLine(const std::vector<std::string>& lines, size_t& idx, std::string& out) {
    while (idx < lines.size()) {
        const std::string line = trim(lines[idx++]);
        if (!line.empty()) {
            out = line;
            return true;
        }
    }
    return false;
}

bool parseIntLine(const std::string& s, int& out) {
    try {
        size_t pos = 0;
        const int v = std::stoi(s, &pos);
        if (pos != s.size()) return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

bool parseDoubleList(const std::string& s, std::vector<double>& out) {
    out.clear();
    std::istringstream iss(s);
    double v = 0.0;
    while (iss >> v) out.push_back(v);
    return !out.empty() && iss.eof();
}

struct ParsedCameraBlock {
    int width{0};
    int height{0};
    std::array<double, 9> K{};
    std::array<double, 4> D{};
    bool has_matrix{false};
    bool has_distortion{false};
};

bool parseCameraParamBlocks(const std::vector<std::string>& lines,
                            ParsedCameraBlock& rgb,
                            ParsedCameraBlock& ir,
                            std::string* error) {
    std::string current_profile;
    for (size_t idx = 0; idx < lines.size();) {
        const std::string line = trim(lines[idx++]);
        if (line.empty()) continue;

        if (!line.empty() && line[0] == '#') {
            const std::string lower = toLowerAscii(line);
            if (lower.find("rgb") != std::string::npos) {
                current_profile = "rgb";
            } else if (lower.find("ir") != std::string::npos) {
                current_profile = "ir";
            }
            continue;
        }
        if (current_profile.empty()) continue;

        ParsedCameraBlock& block = (current_profile == "rgb") ? rgb : ir;
        const std::string lower = toLowerAscii(line);
        if (lower == "width") {
            std::string value_line;
            if (!readNextValueLine(lines, idx, value_line) || !parseIntLine(value_line, block.width)) {
                if (error) *error = "failed to parse width for profile " + current_profile;
                return false;
            }
        } else if (lower == "height") {
            std::string value_line;
            if (!readNextValueLine(lines, idx, value_line) || !parseIntLine(value_line, block.height)) {
                if (error) *error = "failed to parse height for profile " + current_profile;
                return false;
            }
        } else if (lower == "camera matrix") {
            std::vector<double> values;
            for (int row = 0; row < 3; ++row) {
                std::string value_line;
                if (!readNextValueLine(lines, idx, value_line) || !parseDoubleList(value_line, values) || values.size() != 3) {
                    if (error) *error = "failed to parse 3x3 camera matrix for profile " + current_profile;
                    return false;
                }
                for (int col = 0; col < 3; ++col) {
                    block.K[row * 3 + col] = values[col];
                }
            }
            block.has_matrix = true;
        } else if (lower == "distortion") {
            std::string value_line;
            std::vector<double> values;
            if (!readNextValueLine(lines, idx, value_line) || !parseDoubleList(value_line, values) || values.size() != 4) {
                if (error) *error = "failed to parse fisheye distortion[4] for profile " + current_profile;
                return false;
            }
            for (int i = 0; i < 4; ++i) block.D[i] = values[i];
            block.has_distortion = true;
        }
    }
    return true;
}

} // namespace

bool loadCameraParamFromTextFile(const std::string& path,
                                 const std::string& profile,
                                 CameraParam& out,
                                 std::string* error) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        if (error) *error = "failed to open file";
        return false;
    }

    std::vector<std::string> lines;
    std::string line;
    while (std::getline(ifs, line)) lines.push_back(line);

    ParsedCameraBlock rgb;
    ParsedCameraBlock ir;
    if (!parseCameraParamBlocks(lines, rgb, ir, error)) return false;

    const std::string key = toLowerAscii(trim(profile));
    const ParsedCameraBlock* block = nullptr;
    if (key == "rgb") {
        block = &rgb;
    } else if (key == "ir") {
        block = &ir;
    } else {
        if (error) *error = "camera param profile must be rgb or ir";
        return false;
    }

    if (!block->has_matrix || !block->has_distortion || block->width <= 0 || block->height <= 0) {
        if (error) *error = "requested profile is missing width/height/matrix/distortion";
        return false;
    }

    const double preserved_depth_scale = out.depth_scale;
    CameraParam parsed = out;
    parsed.fx = block->K[0];
    parsed.skew = block->K[1];
    parsed.cx = block->K[2];
    parsed.fy = block->K[4];
    parsed.cy = block->K[5];
    parsed.k1 = block->D[0];
    parsed.k2 = block->D[1];
    parsed.k3 = block->D[2];
    parsed.k4 = block->D[3];
    parsed.k5 = 0.0;
    parsed.k6 = 0.0;
    parsed.p1 = 0.0;
    parsed.p2 = 0.0;
    parsed.fisheye = true;
    parsed.depth_scale = preserved_depth_scale;
    parsed.alignedSize = cv::Size(block->width, block->height);
    out = parsed;
    return true;
}

std::string cameraParamSummary(const CameraParam& cam) {
    std::ostringstream oss;
    oss << "model=" << (cam.fisheye ? "fisheye" : "pinhole")
        << " size=" << cam.alignedSize.width << "x" << cam.alignedSize.height
        << " fx=" << cam.fx
        << " fy=" << cam.fy
        << " cx=" << cam.cx
        << " cy=" << cam.cy
        << " skew=" << cam.skew
        << " dist=[" << cam.k1 << "," << cam.k2 << "," << cam.k3 << "," << cam.k4;
    if (!cam.fisheye) {
        oss << "," << cam.k5 << "," << cam.k6 << "," << cam.p1 << "," << cam.p2;
    }
    oss << "] depth_scale=" << cam.depth_scale;
    return oss.str();
}
