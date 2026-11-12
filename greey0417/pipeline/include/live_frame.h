#pragma once
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>
#include <opencv2/opencv.hpp>

// One atomic packet keeps the UI state and JPEG from the same processed frame.
// The packet lives in tmpfs; this does not write an image to the SD card per frame.
inline bool publish_live_frame(const char* packet_path, int frame_id,
                               double source_fps, double source_frames,
                               double processing_ms, const cv::Mat& frame,
                               const std::string& state_file) {
    if (!packet_path || !*packet_path) return true;
    std::ifstream input(state_file);
    if (!input) return false;
    const std::string state((std::istreambuf_iterator<char>(input)), {});
    if (state.empty()) return false;
    std::vector<unsigned char> jpeg;
    if (!cv::imencode(".jpg", frame, jpeg, {cv::IMWRITE_JPEG_QUALITY, 82})) return false;
    std::ostringstream meta;
    meta << "{\"frame_id\":" << frame_id
         << ",\"source_fps\":" << source_fps
         << ",\"source_frames\":" << source_frames
         << ",\"processing_ms\":" << processing_ms
         << ",\"ui_state\":" << state << "}";
    const std::string json = meta.str();
    const auto size = static_cast<std::uint32_t>(json.size());
    const unsigned char header[4] = {
        static_cast<unsigned char>(size), static_cast<unsigned char>(size >> 8),
        static_cast<unsigned char>(size >> 16), static_cast<unsigned char>(size >> 24)};
    const std::string tmp = std::string(packet_path) + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        out.write(json.data(), json.size());
        out.write(reinterpret_cast<const char*>(jpeg.data()), jpeg.size());
        out.close();
        if (!out) return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, packet_path, ec);
    return !ec;
}
