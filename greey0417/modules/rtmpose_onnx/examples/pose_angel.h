#ifndef POSE_ANGEL_H
#define POSE_ANGEL_H

#include <vector>
#include <map>
#include <string>
#include "rtmpose.h"
struct Point {
    float x;
    float y;
};

struct AngleResult {
    float A;
    float B;
    float C;
};
class Decision {
private:
    const int HUMAN_ANGLE = 25;
    const float ASPECT_RATIO = 0.6f;
    const int Vertical_threshold = 30;
    const int Horizontal_threshold = 30;
    int ATHERPOSE = 0;

    float getAngleByLine(const std::vector<Point>& line1, const std::vector<Point>& line2);
    AngleResult getAngleByPoint(const Point& p1, const Point& p2, const Point& p3);

public:
    Decision();
    std::vector<float> angel_cal(const std::vector<keypoint>& keypoints);
};

#endif // POSE_ANGEL_H