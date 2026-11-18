#pragma once
// Offline experiment only. Intervals default to 1; production behavior is unchanged.
#include <algorithm>
#include <array>
#include <cstdlib>
#include <vector>
#include <opencv2/opencv.hpp>
#include "fastestdet_types.h"
#include "infer_mobilenetv3_onnx.h"

class ExperimentSchedule {
public:
    static int interval(const char* name) {
        const char* value = std::getenv(name);
        if (!value) return 1;
        char* end = nullptr;
        const long n = std::strtol(value, &end, 10);
        return end != value && *end == '\0' && n >= 1 && n <= 5 ? int(n) : 1;
    }
    int det_interval = interval("DMS_EXPERIMENT_DET_INTERVAL");
    int belt_interval = interval("DMS_EXPERIMENT_BELT_INTERVAL");
    int frame = -1, detection_frame = -1;
    bool enabled() const { return det_interval > 1 || belt_interval > 1; }
    void reset() { frame = detection_frame = -1; previous.release(); boxes.clear(); belts = {}; }
    void begin(const cv::Mat& bgr) {
        ++frame;
        if (det_interval > 1) cv::cvtColor(bgr, current, cv::COLOR_BGR2GRAY);
    }
    bool track(std::vector<FastestDet>& result) {
        if (det_interval == 1 || boxes.empty() || previous.empty() ||
            current.size() != previous.size() || frame - detection_frame >= det_interval) return false;
        std::vector<cv::Point2f> points;
        std::vector<size_t> ends;
        for (const auto& b : boxes) {
            cv::Rect roi = cv::Rect(b.x1,b.y1,b.x2-b.x1,b.y2-b.y1) & cv::Rect(0,0,previous.cols,previous.rows);
            if (roi.area() < 64) return false;
            std::vector<cv::Point2f> p;
            cv::goodFeaturesToTrack(previous(roi), p, 12, .02, 5);
            if (p.size() < 4) return false;
            for (auto v : p) points.push_back(v + cv::Point2f(float(roi.x),float(roi.y)));
            ends.push_back(points.size());
        }
        std::vector<cv::Point2f> next;
        std::vector<unsigned char> ok;
        std::vector<float> errors;
        cv::calcOpticalFlowPyrLK(previous,current,points,next,ok,errors,cv::Size(15,15),2,
            cv::TermCriteria(cv::TermCriteria::COUNT|cv::TermCriteria::EPS,10,.03));
        result = boxes;
        size_t begin = 0;
        for (size_t i=0;i<boxes.size();++i) {
            std::vector<float> dx,dy;
            for (size_t j=begin;j<ends[i];++j) if (ok[j] && errors[j]<20) {
                dx.push_back(next[j].x-points[j].x); dy.push_back(next[j].y-points[j].y);
            }
            begin=ends[i];
            if (dx.size()<4) return false;
            std::sort(dx.begin(),dx.end());std::sort(dy.begin(),dy.end());
            const float x=dx[dx.size()/2],y=dy[dy.size()/2];
            if (std::abs(x)>32 || std::abs(y)>32 || dx.back()-dx.front()>24 || dy.back()-dy.front()>24) return false;
            auto& b=result[i];
            b.x1=std::clamp(b.x1+cvRound(x),0,current.cols-1);
            b.x2=std::clamp(b.x2+cvRound(x),0,current.cols);
            b.y1=std::clamp(b.y1+cvRound(y),0,current.rows-1);
            b.y2=std::clamp(b.y2+cvRound(y),0,current.rows);
            if (b.x2<=b.x1 || b.y2<=b.y1) return false;
        }
        return true;
    }
    void remember(const std::vector<FastestDet>& result, bool fresh) {
        if (fresh) detection_frame=frame;
        if (det_interval>1) {boxes=result;previous=current.clone();}
    }
    struct BeltEntry {
        int frame=-100;
        cv::Rect roi;
        cv::Mat patch;
        MobilenetV3OnnxResult result;
    };
    std::array<BeltEntry,2> belts;
    bool reuse_belt(int worker,const cv::Rect& roi,const cv::Mat& image,MobilenetV3OnnxResult& result) {
        if (belt_interval==1 || worker<0 || worker>1) return false;
        auto& e=belts[worker];
        const double intersection=(roi & e.roi).area();
        const double union_area=roi.area()+e.roi.area()-intersection;
        if (frame-e.frame>=belt_interval || e.result.index<0 || union_area<=0 || intersection/union_area<.6 || e.patch.empty()) return false;
        cv::Mat patch,difference;
        cv::resize(image,patch,cv::Size(16,16));cv::absdiff(patch,e.patch,difference);
        if (cv::mean(difference)[0]>8) return false;
        result=e.result;
        return true;
    }
    void save_belt(int worker,const cv::Rect& roi,const cv::Mat& image,const MobilenetV3OnnxResult& result) {
        if (belt_interval==1 || worker<0 || worker>1) return;
        auto& e=belts[worker];e.frame=frame;e.roi=roi;e.result=result;
        cv::resize(image,e.patch,cv::Size(16,16));
    }
private:
    cv::Mat previous,current;
    std::vector<FastestDet> boxes;
};
