#include "experiment_schedule.h"
#include <cassert>
#include <iostream>
int main() {
    ExperimentSchedule s;
    s.det_interval=3;s.belt_interval=3;
    cv::Mat image(120,160,CV_8UC3);cv::RNG(42).fill(image,cv::RNG::UNIFORM,0,255);
    std::vector<FastestDet> boxes{{20,20,120,100,.9f,2}},result;
    s.begin(image);assert(!s.track(result));s.remember(boxes,true);
    s.begin(image);assert(s.track(result));assert(result[0].x1==20);s.remember(result,false);
    s.begin(image);assert(s.track(result));s.remember(result,false);
    s.begin(image);assert(!s.track(result));
    cv::Mat patch(40,40,CV_8UC1,cv::Scalar(50));
    MobilenetV3OnnxResult belt{0,"fastened",.9f},cached;
    s.save_belt(0,cv::Rect(10,10,40,40),patch,belt);
    assert(s.reuse_belt(0,cv::Rect(10,10,40,40),patch,cached));
    assert(!s.reuse_belt(-1,cv::Rect(10,10,40,40),patch,cached));
    assert(!s.reuse_belt(0,cv::Rect(100,10,40,40),patch,cached));
    assert(!s.reuse_belt(0,cv::Rect(10,10,40,40),patch+30,cached));
    s.frame+=3;assert(!s.reuse_belt(0,cv::Rect(10,10,40,40),patch,cached));
    s.reset();assert(s.frame==-1);assert(!s.reuse_belt(0,cv::Rect(10,10,40,40),patch,cached));
    std::cout << "PASS: tracking interval, belt appearance/ROI/age invalidation, reset\n";
}
