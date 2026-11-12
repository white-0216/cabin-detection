#include "pipeline_visualizer.h"
#include "detection.h"
#include "behavior_eval.h"
#include "height_estimate.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

void PipelineVisualizer::draw(const std::vector<PersonResult>& results,
                               const cv::Mat& frame,
                               cv::Mat& vis) {
    if (frame.empty()) {
        vis.release();
        return;
    }

    const int panel_margin = 12;
    const int card_gap = 10;
    const int card_width = 320;
    const int title_h = 28;
    const int card_header_h = 24;
    const int card_line_h = 18;
    const double card_font = 0.5;
    const int card_thickness = 1;
    const cv::Scalar panel_bg(22, 24, 28);
    const cv::Scalar panel_divider(60, 64, 72);
    const cv::Scalar card_bg(34, 38, 46);
    const cv::Scalar card_text(235, 238, 242);
    const cv::Scalar card_subtle(170, 178, 188);
    const cv::Scalar card_empty(110, 118, 128);

    // Draw skeleton using hardcoded skeleton_links (same as rtmpose.cpp lines 216-218)
    static const std::vector<std::pair<int, int>> skeleton_links{
        {15, 13}, {13, 11}, {16, 14}, {14, 12}, {11, 12},
        {5, 11}, {6, 12}, {5, 6}, {5, 7}, {6, 8}, {7, 9},
        {8, 10}, {1, 2}, {0, 1}, {0, 2}, {1, 3}, {2, 4}, {3, 5}, {4, 6}};
    static const std::vector<cv::Scalar> person_colors = {
        cv::Scalar(0, 215, 255),
        cv::Scalar(255, 0, 255),
        cv::Scalar(255, 144, 30),
        cv::Scalar(0, 255, 0),
        cv::Scalar(0, 140, 255)
    };

    // Dashboard ROI drawing block omitted (requires BehaviorOnnxConfig not available here)

    auto fmt_overlay_mm = [](float v) {
        return (v > 0.f && std::isfinite(v)) ? cv::format("%.0f", v) : std::string("N/A");
    };
    auto fmt_prob = [](float v) {
        return (v > 0.f && std::isfinite(v)) ? cv::format("%.2f", v) : std::string("n/a");
    };
    auto map_babyseat_dir = [](const std::string& label) {
        std::string key;
        key.reserve(label.size());
        for (unsigned char ch : label) {
            if (std::isalnum(ch)) {
                key.push_back(static_cast<char>(std::tolower(ch)));
            }
        }
        if (key == "forward") return std::string("前向");
        if (key == "back" || key == "backward" || key == "rearward") return std::string("后向");
        return label;
    };
    auto fmt_label_prob = [&](const std::string& label, float prob) {
        const std::string value = label.empty() ? std::string("n/a") : label;
        return value + " (" + fmt_prob(prob) + ")";
    };
    auto fmt_bodytype = [](const PersonResult& result) {
        if (result.bodytype_label.empty()) {
            return std::string("n/a");
        }
        const float conf = std::clamp(result.bodytype_conf, 0.f, 1.f);
        return result.bodytype_label + cv::format(" (%.2f, %d feat)",
                                                   conf,
                                                   result.bodytype_valid_features);
    };

    // Normalize label key helper (inline)
    auto normalize_label_key = [](const std::string& label) {
        std::string key;
        key.reserve(label.size());
        for (unsigned char ch : label) {
            if (std::isalnum(ch)) {
                key.push_back(static_cast<char>(std::tolower(ch)));
            }
        }
        return key;
    };

    struct ResultCard {
        std::vector<std::string> lines;
        cv::Scalar accent;
        int height{0};
    };
    struct FixedSlot {
        const char* seat_key;
        const char* title;
        const char* badge;
        const PersonResult* result{nullptr};
        ResultCard card;
    };
    std::array<FixedSlot, 2> slots{{
        {"front_left", "front_left", "FL", nullptr, {}},
        {"front_right", "front_right", "FR", nullptr, {}},
    }};
    for (const auto& r : results) {
        const std::string det_key = normalize_label_key(r.det_label);
        if (det_key == "babyseat") {
            continue;
        }
        for (auto& slot : slots) {
            if (!slot.result && r.seat_region == slot.seat_key) {
                slot.result = &r;
                break;
            }
        }
    }

    for (auto& slot : slots) {
        const PersonResult* r = slot.result;
        slot.card.lines.push_back(slot.title);
        if (!r) {
            slot.card.accent = card_empty;
            slot.card.lines.push_back("target: n/a");
            slot.card.lines.push_back("det_conf: n/a");
            slot.card.lines.push_back("face_conf: n/a");
            slot.card.lines.push_back("belt: n/a");
            slot.card.lines.push_back("age: n/a");
            slot.card.lines.push_back("gender: n/a");
            slot.card.lines.push_back("bodytype: n/a");
            slot.card.lines.push_back("babyseat_dir: n/a");
            slot.card.lines.push_back("foot/head: n/a");
            slot.card.lines.push_back("height M/E: n/a / n/a");
            slot.card.lines.push_back("height unclamped M/E: n/a / n/a");
            slot.card.lines.push_back("height conf M/E: n/a / n/a");
        } else {
            slot.card.accent = (r->foot_on_dashboard || r->head_near_dashboard)
                ? cv::Scalar(0, 96, 255)
                : cv::Scalar(0, 200, 120);
            const std::string det_name = r->det_label.empty() ? std::to_string(r->det.cls) : r->det_label;
            slot.card.lines.push_back("target: " + det_name);
            slot.card.lines.push_back("det_conf: " + fmt_prob(r->det.score));
            slot.card.lines.push_back("face_conf: " + fmt_prob(r->face_score));
            slot.card.lines.push_back("belt: " + fmt_label_prob(r->belt_label, r->belt_prob));
            slot.card.lines.push_back("age: " + fmt_label_prob(r->age_label, r->age_prob));
            slot.card.lines.push_back("gender: " + fmt_label_prob(r->gender_label, r->gender_prob));
            slot.card.lines.push_back("bodytype: " + fmt_bodytype(*r));
            slot.card.lines.push_back("babyseat_dir: " + fmt_label_prob(map_babyseat_dir(r->babyseat_dir_label),
                                                                         r->babyseat_dir_prob));
            slot.card.lines.push_back(
                cv::format("foot/head: %s(%.2f)  %s(%.2f)",
                           r->foot_on_dashboard ? "Y" : "N", r->foot_on_dashboard_score,
                           r->head_near_dashboard ? "Y" : "N", r->head_near_dashboard_score));
            slot.card.lines.push_back("height M/E: " + fmt_overlay_mm(r->height_mm) +
                                      " / " + fmt_overlay_mm(r->height_mm_est));
            slot.card.lines.push_back("height unclamped M/E: " + fmt_overlay_mm(r->height_mm_unclamped) +
                                      " / " + fmt_overlay_mm(r->height_mm_est_unclamped));
            slot.card.lines.push_back("height conf M/E: " + fmt_prob(r->height_conf) +
                                      " / " + fmt_prob(r->height_conf_est));
        }
        slot.card.height = card_header_h + static_cast<int>(slot.card.lines.size()) * card_line_h + 14;
    }

    int max_card_height = 0;
    for (const auto& slot : slots) {
        max_card_height = std::max(max_card_height, slot.card.height);
    }
    const int panel_width = card_width * 2 + panel_margin * 3;
    vis = cv::Mat(frame.rows, frame.cols + panel_width, frame.type(), panel_bg);
    frame.copyTo(vis(cv::Rect(0, 0, frame.cols, frame.rows)));

    for (size_t pidx = 0; pidx < results.size(); ++pidx) {
        const auto& r = results[pidx];
        const auto& kps = r.kps2d;
        if (!kps.empty()) {
            cv::Scalar base = person_colors[pidx % person_colors.size()];
            for (size_t i = 0; i < kps.size(); ++i) {
                if (std::isfinite(kps[i].x) && std::isfinite(kps[i].y)) {
                    cv::circle(vis, kps[i], 5, base, -1);
                }
            }
            for (const auto& link : skeleton_links) {
                if (link.first < static_cast<int>(kps.size()) &&
                    link.second < static_cast<int>(kps.size()) &&
                    std::isfinite(kps[link.first].x) && std::isfinite(kps[link.first].y) &&
                    std::isfinite(kps[link.second].x) && std::isfinite(kps[link.second].y)) {
                    cv::line(vis, kps[link.first], kps[link.second], base, 3);
                }
            }
        }
    }

    cv::line(vis, cv::Point(frame.cols, 0), cv::Point(frame.cols, vis.rows - 1), panel_divider, 1);
    cv::putText(vis, "Front Passenger Results",
                cv::Point(frame.cols + panel_margin, panel_margin + 18),
                cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(245, 247, 250), 2, cv::LINE_AA);

    for (size_t pidx = 0; pidx < results.size(); ++pidx) {
        const auto& r = results[pidx];
        const bool is_babyseat_result = (normalize_label_key(r.det_label) == "babyseat");
        cv::Scalar box_color = (r.foot_on_dashboard || r.head_near_dashboard)
            ? cv::Scalar(0, 0, 255)
            : (is_babyseat_result ? cv::Scalar(0, 180, 255) : cv::Scalar(0, 255, 0));
        cv::rectangle(vis, r.det.bbox, box_color, 2);

        std::string badge;
        if (r.seat_region == "front_left" && !is_babyseat_result) {
            badge = "FL";
        } else if (r.seat_region == "front_right" && !is_babyseat_result) {
            badge = "FR";
        } else {
            badge = "#" + std::to_string(pidx);
        }
        int baseline = 0;
        const cv::Size badge_size = cv::getTextSize(badge, cv::FONT_HERSHEY_SIMPLEX, 0.55, 2, &baseline);
        const int badge_x = std::clamp(r.det.bbox.x, 0, std::max(0, frame.cols - badge_size.width - 10));
        const int badge_y = std::max(24, r.det.bbox.y);
        cv::Rect badge_rect(badge_x, badge_y - badge_size.height - 8,
                            badge_size.width + 10, badge_size.height + 10);
        badge_rect = clampRect(badge_rect, frame.size());
        cv::rectangle(vis, badge_rect, box_color, cv::FILLED);
        cv::putText(vis, badge,
                    cv::Point(badge_rect.x + 5, badge_rect.y + badge_rect.height - 6),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);

        if (r.has_face) {
            cv::rectangle(vis, r.face_bbox, cv::Scalar(255, 0, 255), 2);
        }
    }

    const int card_y = panel_margin + title_h;
    for (size_t slot_idx = 0; slot_idx < slots.size(); ++slot_idx) {
        const auto& slot = slots[slot_idx];
        const int card_x = frame.cols + panel_margin + static_cast<int>(slot_idx) * (card_width + panel_margin);
        cv::Rect card_rect(card_x, card_y, card_width, max_card_height);
        cv::rectangle(vis, card_rect, card_bg, cv::FILLED);
        cv::rectangle(vis, card_rect, slot.card.accent, 2);
        cv::rectangle(vis,
                      cv::Rect(card_rect.x, card_rect.y, 8, card_rect.height),
                      slot.card.accent, cv::FILLED);

        int text_y = card_rect.y + 22;
        for (size_t i = 0; i < slot.card.lines.size(); ++i) {
            const cv::Scalar color = (i == 0) ? cv::Scalar(255, 255, 255)
                                              : (slot.result ? card_text : card_subtle);
            const double font = (i == 0) ? 0.58 : card_font;
            const int thickness = (i == 0) ? 2 : card_thickness;
            cv::putText(vis, slot.card.lines[i],
                        cv::Point(card_rect.x + 16, text_y),
                        cv::FONT_HERSHEY_SIMPLEX, font, color, thickness, cv::LINE_AA);
            text_y += card_line_h;
        }
    }
}
