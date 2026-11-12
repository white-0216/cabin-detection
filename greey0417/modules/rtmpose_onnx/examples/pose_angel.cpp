#include <vector>
#include <cmath>
#include <map>
#include <iostream>
#include <iomanip>
#include "pose_angel.h"
#include <math.h>
// const std::map<int, std::string> COCO_keypoint_indexes = {
//     {0, "鼻子"},
//     {1, "左眼"},
//     {2, "右眼"},
//     {3, "左耳"},
//     {4, "右耳"},
//     {5, "左肩"},
//     {6, "右肩"},
//     {7, "左肘"},
//     {8, "右肘"},
//     {9, "左手腕"},
//     {10, "右手腕"},
//     {11, "左髋"},
//     {12, "右髋"},
//     {13, "左膝"},
//     {14, "右膝"},
//     {15, "左脚踝"},
//     {16, "右脚踝"}
// };
Decision::Decision() {}
// std::vector<float> Decision::angel_cal(const std::vector<keypoint>& keypoints) {
//     // 关键点提取
//     Point nose= {keypoints[0].x, keypoints[0].y};

//     Point Left_Ear = {keypoints[3].x, keypoints[3].y};

//     Point Right_Ear = {keypoints[4].x, keypoints[4].y};

//     Point Left_Shoulder = {keypoints[5].x, keypoints[5].y};

//     Point Right_Shoulder = {keypoints[6].x, keypoints[6].y};

//     Point Left_Hip = {keypoints[11].x, keypoints[11].y};

//     Point Right_Hip = {keypoints[12].x, keypoints[12].y};

//     Point Left_Knee = {keypoints[13].x, keypoints[13].y};

//     Point Right_Knee = {keypoints[14].x, keypoints[14].y}; // 修正索引15->14

//     Point Left_Ankle = {keypoints[15].x, keypoints[15].y};

//     Point Right_Ankle = {keypoints[16].x, keypoints[16].y};


//     // 计算中心点
//     Point Shoulders_c = {
//         (Left_Shoulder.x + Right_Shoulder.x) / 2,
//         (Left_Shoulder.y + Right_Shoulder.y) / 2
//     };
//     Point Hips_c = {
//         (Left_Hip.x + Right_Hip.x) / 2,
//         (Left_Hip.y + Right_Hip.y) / 2
//     };
//     Point Knee_c = {
//         (Left_Knee.x + Right_Knee.x) / 2,
//         (Left_Knee.y + Right_Knee.y) / 2
//     };
//     Point Ankle_c = {
//         (Left_Ankle.x + Right_Ankle.x) / 2,
//         (Left_Ankle.y + Right_Ankle.y) / 2
//     };
//     // for (int i = 0; i < 17; i++)   
//     // {
//     //     // if (keypoints[i].score < 0.1) {
//     //     //     keypoints[i].x = 0;
//     //     //     keypoints[i].y = 0;
//     //     // }
//     //     printf("keypoints[%d].score:%.2f\n",i,keypoints[i].score);
//     //     // printf("keypoints[%d].x:%.2f\n",i,keypoints[i].x);
//     //     // printf("keypoints[%d].y:%.2f\n",i,keypoints[i].y);
//     // }
//     // 计算身体角度
//     //float human_angle = getAngleByLine({Shoulders_c, Hips_c}, {{0, 0}, {10, 0}});
//     //float human_angle = getAngleByLine({Left_Shoulder, Left_Hip}, {Left_Knee,Left_Hip});
//     //float human_angle = getAngleByLine({Shoulders_c, Hips_c}, {Knee_c,Hips_c});
//     // 计算宽高比
//     //auto aspect_ratio = aspectRatio(boxes);
//     //计算肩部中心点与胯部中心点的垂直距离差
//     //float human_shoulderhip= std::abs(Shoulders_c.y - Hips_c.y);


//     //计算肩部胯部膝盖夹角
//     AngleResult Shoulders_Hip_Knee_angle=getAngleByPoint(Shoulders_c,Hips_c,Knee_c);
//     AngleResult Shoulders_Hip_Knee_Right_angle=getAngleByPoint(Right_Shoulder,Right_Hip,Right_Knee);
//     AngleResult Shoulders_Hip_Knee_Left_angle=getAngleByPoint(Left_Shoulder,Left_Hip,Left_Knee);
//     //计算胯部膝盖小腿夹角
//     AngleResult Hip_Knee_Ankle_angle=getAngleByPoint(Hips_c,Knee_c,Right_Ankle);
//     AngleResult Hip_Knee_Ankle_Right_angle=getAngleByPoint(Right_Hip,Right_Knee,Right_Ankle);
//     AngleResult Hip_Knee_Ankle_Left_angle=getAngleByPoint(Left_Hip,Left_Knee,Left_Ankle);
//     // 鼻子 胯部 膝盖夹角
//     AngleResult Nose_Hip_Knee_angle=getAngleByPoint(nose,Hips_c,Knee_c);
//     AngleResult Nose_Hip_Knee_Left_angle=getAngleByPoint(nose,Left_Hip,Left_Knee);
//     AngleResult Nose_Hip_Knee_Right_angle=getAngleByPoint(nose,Right_Hip,Right_Knee);
//     //肩膀 胯部 脚踝夹角
//     AngleResult Shoulders_Hip_Ankle_angle=getAngleByPoint(Shoulders_c,Hips_c,Ankle_c);
//     AngleResult Shoulders_Hip_Ankle_Left_angle=getAngleByPoint(Left_Shoulder,Left_Hip,Left_Ankle);
//     AngleResult Shoulders_Hip_Ankle_Right_angle=getAngleByPoint(Right_Shoulder,Right_Hip,Right_Ankle);
//     std::vector<float> angel_result;
//     angel_result.push_back(Shoulders_Hip_Knee_angle.B);//0
//     angel_result.push_back(Shoulders_Hip_Knee_Right_angle.B);
//     angel_result.push_back(Shoulders_Hip_Knee_Left_angle.B);
//     angel_result.push_back(Hip_Knee_Ankle_angle.B);//3
//     angel_result.push_back(Hip_Knee_Ankle_Right_angle.B);
//     angel_result.push_back(Hip_Knee_Ankle_Left_angle.B);
//     angel_result.push_back(Nose_Hip_Knee_angle.B);//6
//     angel_result.push_back(Nose_Hip_Knee_Right_angle.B);
//     angel_result.push_back(Nose_Hip_Knee_Left_angle.B);
//     angel_result.push_back(Shoulders_Hip_Ankle_angle.B);
//     angel_result.push_back(Shoulders_Hip_Ankle_Right_angle.B);
//     angel_result.push_back(Shoulders_Hip_Ankle_Left_angle.B);
//     // printf("身体角度:%.2f°\n",human_angle);
//     // printf(" Human_shoulderhip:%.2f\n",human_shoulderhip);
//     // printf(" 肩部 胯部 膝盖夹角中心位置:[%.2f,%.2f,%2.f]°\n",Shoulders_Hip_Knee_angle.A,Shoulders_Hip_Knee_angle.B,Shoulders_Hip_Knee_angle.C);
//     // printf(" 肩部 胯部 膝盖夹角右角度:[%.2f,%.2f,%2.f]°\n",Shoulders_Hip_Knee_Right_angle.A,Shoulders_Hip_Knee_Right_angle.B,Shoulders_Hip_Knee_Right_angle.C);
//     // printf(" 肩部 胯部 膝盖夹角左角度:[%.2f,%.2f,%2.f]°\n",Shoulders_Hip_Knee_Left_angle.A,Shoulders_Hip_Knee_Left_angle.B,Shoulders_Hip_Knee_Left_angle.C);
//     // printf(" 胯部 膝盖 小腿夹角中心位置:[%.2f,%.2f,%2.f]°\n",Hip_Knee_Ankle_angle.A,Hip_Knee_Ankle_angle.B,Hip_Knee_Ankle_angle.C);
//     // printf(" 胯部 膝盖 小腿夹角右角度:[%.2f,%.2f,%2.f]°\n",Hip_Knee_Ankle_Right_angle.A,Hip_Knee_Ankle_Right_angle.B,Hip_Knee_Ankle_Right_angle.C);
//     // printf(" 胯部 膝盖 小腿夹角左角度:[%.2f,%.2f,%2.f]°\n",Hip_Knee_Ankle_Left_angle.A,Hip_Knee_Ankle_Left_angle.B,Hip_Knee_Ankle_Left_angle.C);
//     // printf(" 鼻子 胯部 膝盖夹角中心位置:[%.2f,%.2f,%2.f]°\n",Nose_Hip_Knee_angle.A,Nose_Hip_Knee_angle.B,Nose_Hip_Knee_angle.C);
//     // printf(" 鼻子 胯部 膝盖夹角右角度:[%.2f,%.2f,%2.f]°\n",Nose_Hip_Knee_Right_angle.A,Nose_Hip_Knee_Right_angle.B,Nose_Hip_Knee_Right_angle.C);
//     // printf(" 鼻子 胯部 膝盖夹角左角度:[%.2f,%.2f,%2.f]°\n",Nose_Hip_Knee_Left_angle.A,Nose_Hip_Knee_Left_angle.B,Nose_Hip_Knee_Left_angle.C);
//     // printf(" 肩膀 胯部 脚踝夹角中心位置:[%.2f,%.2f,%2.f]°\n",Shoulders_Hip_Ankle_angle.A,Shoulders_Hip_Ankle_angle.B,Shoulders_Hip_Ankle_angle.C);
//     // printf(" 肩膀 胯部 脚踝夹角右角度:[%.2f,%.2f,%2.f]°\n",Shoulders_Hip_Ankle_Right_angle.A,Shoulders_Hip_Ankle_Right_angle.B,Shoulders_Hip_Ankle_Right_angle.C);
//     // printf(" 肩膀 胯部 脚踝夹角左角度:[%.2f,%.2f,%2.f]°\n",Shoulders_Hip_Ankle_Left_angle.A,Shoulders_Hip_Ankle_Left_angle.B,Shoulders_Hip_Ankle_Left_angle.C);
//     // printf("-------------------------------------------------------------------\n");
//     // printf(" 肩部 胯部 膝盖夹角中心位置:%.2f°\n",Shoulders_Hip_Knee_angle.B);
//     // printf(" 肩部 胯部 膝盖夹角右角度  :%.2f°\n",Shoulders_Hip_Knee_Right_angle.B);
//     // printf(" 肩部 胯部 膝盖夹角左角度  :%.2f°\n",Shoulders_Hip_Knee_Left_angle.B);
//     // printf("-------------------------------------------------------------------\n");
//     // printf(" 胯部 膝盖 小腿夹角中心位置:%.2f°\n",Hip_Knee_Ankle_angle.B);
//     // printf(" 胯部 膝盖 小腿夹角右角度  :%.2f°\n",Hip_Knee_Ankle_Right_angle.B);
//     // printf(" 胯部 膝盖 小腿夹角左角度  :%.2f°\n",Hip_Knee_Ankle_Left_angle.B);
//     // printf("-------------------------------------------------------------------\n");
//     // printf(" 鼻子 胯部 膝盖夹角中心位置:%.2f°\n",Nose_Hip_Knee_angle.B);
//     // printf(" 鼻子 胯部 膝盖夹角右角度  :%.2f°\n",Nose_Hip_Knee_Right_angle.B);
//     // printf(" 鼻子 胯部 膝盖夹角左角度  :%.2f°\n",Nose_Hip_Knee_Left_angle.B);
//     // printf("-------------------------------------------------------------------\n");    
//     // printf(" 肩膀 胯部 脚踝夹角中心位置:%.2f°\n",Shoulders_Hip_Ankle_angle.B);
//     // printf(" 肩膀 胯部 脚踝夹角右角度  :%.2f°\n",Shoulders_Hip_Ankle_Right_angle.B);
//     // printf(" 肩膀 胯部 脚踝夹角左角度  :%.2f°\n",Shoulders_Hip_Ankle_Left_angle.B);
//     // printf("-------------------------------------------------------------------\n");    
//     // //身体前倾判断
//     // float front_angle1=0;//front_angle1定义为鼻子 胯部 膝盖夹角
//     // float front_angle2=0;//front_angle2定义为肩膀 胯部 膝盖夹角
//     // float front_angle_threshold=0;
//     // float score_threshold=0.5;
//     // //计算front_angle1
//     // if (keypoints[0].score > score_threshold && keypoints[11].score > score_threshold && keypoints[13].score > score_threshold &&keypoints[0].score > score_threshold && keypoints[12].score > score_threshold && keypoints[14].score > score_threshold)
//     // {
//     //     //front_angle1=getAngleByLine({nose,Hips_c}, {Knee_c,Hips_c});
//     //     front_angle1 = Nose_Hip_Knee_angle.B;
//     // }
//     // else if(keypoints[0].score > score_threshold && keypoints[11].score > score_threshold && keypoints[13].score > score_threshold)
//     // {
//     //     //front_angle1=getAngleByLine({nose,Left_Hip}, {Left_Knee,Left_Hip});
//     //     front_angle1 = Nose_Hip_Knee_Left_angle.B;
//     // }
//     // else if(keypoints[0].score > score_threshold && keypoints[12].score > score_threshold && keypoints[14].score > score_threshold)
//     // {
//     //     //front_angle1=getAngleByLine({Right_Ear,Right_Hip}, {Right_Knee,Right_Hip});
//     //     front_angle1 = Nose_Hip_Knee_Right_angle.B;
//     // }
//     // //计算front_angle2
//     // if (keypoints[5].score > score_threshold && keypoints[11].score > score_threshold && keypoints[13].score > score_threshold &&keypoints[6].score > score_threshold && keypoints[12].score > score_threshold && keypoints[14].score > score_threshold)
//     // {
//     //     //front_angle2=getAngleByLine({Shoulders_c,Hips_c}, {Knee_c,Hips_c});
//     //     front_angle2 = Shoulders_Hip_Knee_angle.B;
//     // }
//     // else if(keypoints[5].score > score_threshold && keypoints[11].score > score_threshold && keypoints[13].score > score_threshold)
//     // {
//     //     //front_angle2=getAngleByLine({Left_Shoulder,Left_Hip}, {Left_Knee,Left_Hip});
//     //     front_angle2 = Shoulders_Hip_Knee_Left_angle.B;
//     // }
//     // else if(keypoints[6].score > score_threshold && keypoints[12].score > score_threshold && keypoints[14].score > score_threshold &&keypoints[6].score > score_threshold && keypoints[12].score > score_threshold && keypoints[14].score > score_threshold)
//     // {
//     //     //front_angle2=getAngleByLine({Right_Shoulder,Right_Hip}, {Right_Knee,Right_Hip});
//     //     front_angle2 = Shoulders_Hip_Knee_Right_angle.B;
//     // }
//     // //脚放在仪表台的判断
//     // float foot_angle=0;
//     // if (keypoints[5].score > score_threshold && keypoints[11].score > score_threshold && keypoints[15].score > score_threshold && keypoints[6].score > score_threshold && keypoints[12].score > score_threshold && keypoints[16].score > score_threshold)
//     // {
//     //     //foot_angle=getAngleByLine({Shoulders_c,Hips_c}, {Ankle_c,Hips_c});
//     //     foot_angle = Shoulders_Hip_Ankle_angle.B;
//     // }
//     // else if(keypoints[5].score > score_threshold&& keypoints[11].score > score_threshold && keypoints[15].score > score_threshold)
//     // {
//     //     //foot_angle=getAngleByLine({Left_Shoulder,Left_Hip}, {Left_Ankle,Left_Hip});
//     //     foot_angle = Shoulders_Hip_Ankle_Left_angle.B;
        
//     // }
//     // else if(keypoints[6].score > score_threshold && keypoints[12].score > score_threshold && keypoints[16].score > score_threshold)
//     // {
//     //     //foot_angle=getAngleByLine({Right_Shoulder,Right_Hip}, {Right_Ankle,Right_Hip});
//     //     foot_angle = Shoulders_Hip_Ankle_Right_angle.B;
//     // }
//     // printf("front_angle1:%.2f°\n",front_angle1);
//     // printf("front_angle2:%.2f°\n",front_angle2);
//     // printf("foot_angle:%.2f°\n",foot_angle);
//     return angel_result;
// }
std::vector<float> Decision::angel_cal(const std::vector<keypoint>& keypoints) {
    // 关键点提取
    Point nose = {keypoints[0].x, keypoints[0].y};
    Point Left_Ear = {keypoints[3].x, keypoints[3].y};
    Point Right_Ear = {keypoints[4].x, keypoints[4].y};
    Point Left_Shoulder = {keypoints[5].x, keypoints[5].y};
    Point Right_Shoulder = {keypoints[6].x, keypoints[6].y};
    Point Left_Hip = {keypoints[11].x, keypoints[11].y};
    Point Right_Hip = {keypoints[12].x, keypoints[12].y};
    Point Left_Knee = {keypoints[13].x, keypoints[13].y};
    Point Right_Knee = {keypoints[14].x, keypoints[14].y}; // 修正索引15->14
    Point Left_Ankle = {keypoints[15].x, keypoints[15].y};
    Point Right_Ankle = {keypoints[16].x, keypoints[16].y};

    // 计算中心点
    Point Shoulders_c = {(Left_Shoulder.x + Right_Shoulder.x) / 2, (Left_Shoulder.y + Right_Shoulder.y) / 2};
    Point Hips_c = {(Left_Hip.x + Right_Hip.x) / 2, (Left_Hip.y + Right_Hip.y) / 2};
    Point Knee_c = {(Left_Knee.x + Right_Knee.x) / 2, (Left_Knee.y + Right_Knee.y) / 2};
    Point Ankle_c = {(Left_Ankle.x + Right_Ankle.x) / 2, (Left_Ankle.y + Right_Ankle.y) / 2};

    // 计算身体角度
    AngleResult Shoulders_Hip_Knee_angle = getAngleByPoint(Shoulders_c, Hips_c, Knee_c);
    AngleResult Shoulders_Hip_Knee_Right_angle = getAngleByPoint(Right_Shoulder, Right_Hip, Right_Knee);
    AngleResult Shoulders_Hip_Knee_Left_angle = getAngleByPoint(Left_Shoulder, Left_Hip, Left_Knee);
    AngleResult Hip_Knee_Ankle_angle = getAngleByPoint(Hips_c, Knee_c, Right_Ankle);
    AngleResult Hip_Knee_Ankle_Right_angle = getAngleByPoint(Right_Hip, Right_Knee, Right_Ankle);
    AngleResult Hip_Knee_Ankle_Left_angle = getAngleByPoint(Left_Hip, Left_Knee, Left_Ankle);
    AngleResult Nose_Hip_Knee_angle = getAngleByPoint(nose, Hips_c, Knee_c);
    AngleResult Nose_Hip_Knee_Left_angle = getAngleByPoint(nose, Left_Hip, Left_Knee);
    AngleResult Nose_Hip_Knee_Right_angle = getAngleByPoint(nose, Right_Hip, Right_Knee);
    AngleResult Shoulders_Hip_Ankle_angle = getAngleByPoint(Shoulders_c, Hips_c, Ankle_c);
    AngleResult Shoulders_Hip_Ankle_Left_angle = getAngleByPoint(Left_Shoulder, Left_Hip, Left_Ankle);
    AngleResult Shoulders_Hip_Ankle_Right_angle = getAngleByPoint(Right_Shoulder, Right_Hip, Right_Ankle);

    std::vector<float> angel_result;
    float score_threshold = 0.3;
    // Function to add angle with score check
    auto add_angle = [&](AngleResult& angle_result, const keypoint& p1, const keypoint& p2, const keypoint& p3) {
        if (p1.score > score_threshold && p2.score > score_threshold && p3.score > score_threshold) {
            angel_result.push_back(angle_result.B);
        } else {
            angel_result.push_back(0.0f);//180.0
        }
    };

    // Push all angles with score checks
    add_angle(Shoulders_Hip_Knee_angle, keypoints[5], keypoints[11], keypoints[13]);  // 肩部-髋部-膝盖
    add_angle(Shoulders_Hip_Knee_Right_angle, keypoints[6], keypoints[12], keypoints[14]);  // 右肩-右髋-右膝
    add_angle(Shoulders_Hip_Knee_Left_angle, keypoints[5], keypoints[11], keypoints[13]);  // 左肩-左髋-左膝
    add_angle(Hip_Knee_Ankle_angle, keypoints[11], keypoints[13], keypoints[15]);  // 髋部-膝盖-脚踝
    add_angle(Hip_Knee_Ankle_Right_angle, keypoints[12], keypoints[14], keypoints[16]);  // 右髋-右膝-右脚踝
    add_angle(Hip_Knee_Ankle_Left_angle, keypoints[11], keypoints[13], keypoints[15]);  // 左髋-左膝-左脚踝
    add_angle(Nose_Hip_Knee_angle, keypoints[0], keypoints[11], keypoints[13]);  // 鼻子-髋部-膝盖
    add_angle(Nose_Hip_Knee_Right_angle, keypoints[0], keypoints[12], keypoints[14]);  // 鼻子-右髋-右膝
    add_angle(Nose_Hip_Knee_Left_angle, keypoints[0], keypoints[11], keypoints[13]);  // 鼻子-左髋-左膝
    add_angle(Shoulders_Hip_Ankle_angle, keypoints[5], keypoints[11], keypoints[15]);  // 肩膀-髋部-脚踝
    add_angle(Shoulders_Hip_Ankle_Right_angle, keypoints[6], keypoints[12], keypoints[16]);  // 右肩-右髋-右脚踝
    add_angle(Shoulders_Hip_Ankle_Left_angle, keypoints[5], keypoints[11], keypoints[15]);  // 左肩-左髋-左脚踝

    return angel_result;
}

float Decision::getAngleByLine(const std::vector<Point>& line1, const std::vector<Point>& line2) {
    float dx1 = line1[0].x - line1[1].x;
    float dy1 = line1[0].y - line1[1].y;
    float dx2 = line2[0].x - line2[1].x;
    float dy2 = line2[0].y - line2[1].y;

    float angle1 = std::atan2(dy1, dx1) * 180 / M_PI;
    float angle2 = std::atan2(dy2, dx2) * 180 / M_PI;
    printf("角度1:%.2f°\n",angle1);
    printf("角度2:%.2f°\n",angle2);
    float insideAngle = std::fabs(angle1 - angle2);
    if (angle1 * angle2 < 0) {
        insideAngle = std::fabs(angle1) + std::fabs(angle2);
        if (insideAngle > 180) insideAngle = 360 - insideAngle;
    }
    return std::fmod(insideAngle, 180.0f);
}

// std::vector<float> aspectRatio(const std::vector<float>& boxes) {
//     float W = boxes[2] - boxes[0];
//     float H = boxes[3] - boxes[1];
//     return {W/H, W, H};
// }

AngleResult Decision::getAngleByPoint(const Point& p1, const Point& p2, const Point& p3) {
    float a = std::hypot(p2.x-p3.x, p2.y-p3.y);
    float b = std::hypot(p1.x-p3.x, p1.y-p3.y);
    float c = std::hypot(p1.x-p2.x, p1.y-p2.y);

    float A = std::acos((a*a - b*b - c*c) / (-2*b*c)) * 180 / M_PI;
    float B = std::acos((b*b - a*a - c*c) / (-2*a*c)) * 180 / M_PI;
    float C = std::acos((c*c - a*a - b*b) / (-2*a*b)) * 180 / M_PI;
    return {A, B, C};
}

// 使用示例：
// Decision dec;
// std::vector<Keypoint> keypoints(17); // 假设有17个关键点
// std::vector<float> boxes = {x1,y1,x2,y2};
// std::string result = dec.is_fallen(keypoints, boxes);