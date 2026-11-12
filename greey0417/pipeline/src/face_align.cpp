#include "face_align.h"

#include <array>
#include <filesystem>
#include <system_error>
#include <vector>

#if PERSON_PIPELINE_HAS_RKNN
#include "infer_ultraface_rknn.h"
#include "infer_mtcnn_rknn.h"
#else
#include "infer_ultraface_onnx.h"
#include "infer_mtcnn_onnx.h"
#endif
#include "detection.h"

bool face_model_is_mtcnn_source(const std::string& model_hint) {
    namespace fs = std::filesystem;
    if (model_hint.empty()) {
        return false;
    }
    std::error_code ec;
    const fs::path hint(model_hint);
    std::vector<fs::path> candidates;
    if (fs::is_directory(hint, ec)) {
        candidates.push_back(hint);
        candidates.push_back(hint / "mtcnn_ort");
        candidates.push_back(hint / "mtcnn-onnxruntime-main" / "mtcnn_ort");
    } else {
        candidates.push_back(hint.parent_path());
        candidates.push_back(hint.parent_path() / "mtcnn_ort");
    }
    for (const auto& dir : candidates) {
        if (dir.empty()) {
            continue;
        }
        if (fs::exists(dir / "pnet.onnx", ec) &&
            fs::exists(dir / "rnet.onnx", ec) &&
            fs::exists(dir / "onet.onnx", ec)) {
            return true;
        }
    }
    return false;
}

bool build_aligned_face_crop_gray(const cv::Mat& gray,
                                  const std::vector<cv::Point2f>& landmarks,
                                  cv::Mat& out_crop) {
    out_crop.release();
    if (gray.empty() || landmarks.size() != 5) {
        return false;
    }

    static const std::array<cv::Point2f, 5> kAlignedFaceTemplate{{
        cv::Point2f(30.2946f, 59.0815f),
        cv::Point2f(65.5318f, 58.8587f),
        cv::Point2f(48.0252f, 81.9847f),
        cv::Point2f(33.5493f, 105.5606f),
        cv::Point2f(62.7299f, 105.3761f),
    }};

    std::vector<cv::Point2f> dst(kAlignedFaceTemplate.begin(), kAlignedFaceTemplate.end());
    cv::Mat inliers;
    cv::Mat affine = cv::estimateAffinePartial2D(landmarks, dst, inliers, cv::LMEDS);
    if (affine.empty()) {
        return false;
    }

    cv::warpAffine(gray, out_crop, affine, cv::Size(96, 128),
                   cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));
    return !out_crop.empty();
}

cv::Rect person_face_search_roi(const cv::Rect& person_rect, const cv::Size& image_size) {
    const cv::Rect clamped = clampRect(person_rect, image_size);
    if (clamped.area() <= 0) {
        return cv::Rect();
    }
    const int upper_h = std::max(1, (clamped.height + 1) / 2);
    return clampRect(cv::Rect(clamped.x, clamped.y, clamped.width, upper_h), image_size);
}

bool detect_primary_face(const cv::Mat& bgr,
                          const cv::Rect& person_rect,
                          const PersonPipeline::Config& cfg,
                          cv::Rect& out_face_bbox,
                          float& out_face_score,
                          std::vector<cv::Point2f>* out_face_landmarks) {
    out_face_bbox = cv::Rect();
    out_face_score = 0.f;
    if (out_face_landmarks) {
        out_face_landmarks->clear();
    }
    if (cfg.face_model.empty()) return false;

    const cv::Rect roi = person_face_search_roi(person_rect, bgr.size());
    if (roi.area() <= 0) return false;

    if (face_model_is_mtcnn_source(cfg.face_model)) {
        std::vector<MtcnnFaceResult> faces;
#if PERSON_PIPELINE_HAS_RKNN
        if (!infer_mtcnn_rknn(cfg.face_model, bgr(roi).clone(), cfg.face_conf, faces, nullptr, cfg.face_iou)) {
#else
        if (!infer_mtcnn_onnx(cfg.face_model, bgr(roi).clone(), cfg.face_conf, faces, cfg.face_iou)) {
#endif
            return false;
        }
        if (faces.empty()) return false;

        const MtcnnFaceResult& best = faces.front();
        cv::Rect face_global(best.bbox.x + roi.x, best.bbox.y + roi.y, best.bbox.width, best.bbox.height);
        face_global = clampRect(face_global, bgr.size());
        if (face_global.area() <= 0) return false;

        out_face_bbox = face_global;
        out_face_score = best.score;
        if (out_face_landmarks) {
            out_face_landmarks->reserve(best.landmarks.size());
            for (const auto& p : best.landmarks) {
                out_face_landmarks->push_back(cv::Point2f(p.x + roi.x, p.y + roi.y));
            }
        }
        return true;
    }

    std::vector<UltraFaceResult> faces;
#if PERSON_PIPELINE_HAS_RKNN
    if (!infer_ultraface_rknn(cfg.face_model, bgr(roi).clone(), cfg.face_conf, faces, nullptr, cfg.face_iou)) {
#else
    if (!infer_ultraface_onnx(cfg.face_model, bgr(roi).clone(), cfg.face_conf, faces, cfg.face_iou)) {
#endif
        return false;
    }
    if (faces.empty()) return false;

    const UltraFaceResult& best = faces.front();
    cv::Rect face_global(best.bbox.x + roi.x, best.bbox.y + roi.y, best.bbox.width, best.bbox.height);
    face_global = clampRect(face_global, bgr.size());
    if (face_global.area() <= 0) return false;

    out_face_bbox = face_global;
    out_face_score = best.score;
    return true;
}
