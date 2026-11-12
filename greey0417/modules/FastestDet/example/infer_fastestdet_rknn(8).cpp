// Copyright (c) 2026
// FastestDet RKNN inference (INT8) - 4 classes.
// Input: 480x480 BGR, INT8, NCHW; no /255. Output drawn to result_rknn_cpp.jpg
// Build:
//   g++ -std=c++17 infer_fastestdet_rknn.cpp -o infer_fastestdet_rknn \\
//     -I$RKNN_TOOLKIT2/include -L$RKNN_TOOLKIT2/lib -lrknn_api \\
//     `pkg-config --cflags --libs opencv4`
// Usage:
//   ./infer_fastestdet_rknn cocoFastestDet_plus.rknn 1.png category.names --ir

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "rknn_api.h"
/*
# 设根目录，方便写
# 设根目录，方便写
RKNN_RT=/home/kickpi/DMS_OMS/third_party/librknn_api

g++ -std=c++17 infer_fastestdet_rknn.cpp -o infer_fastestdet_rknn \
  -I$RKNN_RT/include \
  -L$RKNN_RT/aarch64 -lrknnrt \
  `pkg-config --cflags --libs opencv4`
export LD_LIBRARY_PATH=$RKNN_RT/aarch64:$LD_LIBRARY_PATH   # 或相应架构目录

./infer_fastestdet_rknn models/FastestDet/cocoFastestDet_plus.rknn data/ir/1.png modules/FastestDet/label.txt --ir

./infer_fastestdet_rknn models/FastestDet/cocoFastestDet_plus.rknn data/rgb/1.png modules/FastestDet/label.txt 

*/
static float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
static float tanh_fast(float x){ return 2.f / (1.f + std::exp(-2*x)) - 1.f; }

// category count
const int NUM_CLASSES = 4;

struct Det { int x1,y1,x2,y2; float score; int cls; };

cv::Mat contrast_stretch_percentile(const cv::Mat& ir,
                                    double lo_pct=2.0, double hi_pct=98.0) {
    CV_Assert(ir.channels()==1);
    cv::Mat ir_f;
    ir.convertTo(ir_f, CV_32F);

    cv::Mat flat = ir_f.reshape(1, 1); // 1 x (H*W)
    const float* ptr = flat.ptr<float>(0);
    size_t n = flat.total();
    if (n == 0) throw std::runtime_error("IR image is empty");

    std::vector<float> buf(ptr, ptr + n);
    size_t k_lo = static_cast<size_t>(std::clamp(lo_pct/100.0, 0.0, 1.0) * (n - 1));
    size_t k_hi = static_cast<size_t>(std::clamp(hi_pct/100.0, 0.0, 1.0) * (n - 1));
    std::nth_element(buf.begin(), buf.begin() + k_lo, buf.end());
    float lo = buf[k_lo];
    std::nth_element(buf.begin(), buf.begin() + k_hi, buf.end());
    float hi = buf[k_hi];
    if (hi - lo < 1e-6f) throw std::runtime_error("IR image has near-constant intensity; stretch failed");

    cv::Mat ir_norm = (ir_f - lo) / (hi - lo);
    cv::min(ir_norm, 1.0, ir_norm);
    cv::max(ir_norm, 0.0, ir_norm);
    cv::Mat ir_u8;
    ir_norm.convertTo(ir_u8, CV_8U, 255.0);
    return ir_u8;
}

cv::Mat load_image(const std::string& path, bool as_ir) {
    int flags = as_ir ? cv::IMREAD_UNCHANGED : cv::IMREAD_COLOR;
    cv::Mat img = cv::imread(path, flags);
    if (img.empty()) throw std::runtime_error("Failed to read image: " + path);
    if (!as_ir) return img;

    if (img.channels() > 1) {
        cv::cvtColor(img, img, cv::COLOR_BGR2GRAY);
    }
    cv::Mat stretched = contrast_stretch_percentile(img);
    cv::Mat bgr;
    cv::cvtColor(stretched, bgr, cv::COLOR_GRAY2BGR);
    std::cout << "Loaded IR image " << path << " -> stretched to uint8 and converted to BGR\n";
    return bgr;
}

cv::Mat preprocess(const cv::Mat& img, int w, int h, std::vector<uint8_t>& out) {
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(w, h), 0, 0, cv::INTER_AREA);
    // BGR -> CHW (stack channels)
    std::vector<cv::Mat> ch(3);
    cv::split(resized, ch);
    cv::Mat chw;
    cv::vconcat(ch, chw);
    out.assign(chw.data, chw.data + chw.total());
    return resized;
}

std::vector<Det> nms(const std::vector<Det>& dets, float iou_th=0.45f) {
    std::vector<Det> keep;
    auto sorted = dets;
    std::sort(sorted.begin(), sorted.end(),
              [](auto& a, auto& b){ return a.score > b.score; });
    std::vector<char> removed(sorted.size(), 0);
    for (size_t i=0;i<sorted.size();++i){
        if (removed[i]) continue;
        keep.push_back(sorted[i]);
        for (size_t j=i+1;j<sorted.size();++j){
            if (removed[j]) continue;
            float xx1 = std::max(sorted[i].x1, sorted[j].x1);
            float yy1 = std::max(sorted[i].y1, sorted[j].y1);
            float xx2 = std::min(sorted[i].x2, sorted[j].x2);
            float yy2 = std::min(sorted[i].y2, sorted[j].y2);
            float w = std::max(0.f, xx2-xx1+1);
            float h = std::max(0.f, yy2-yy1+1);
            float inter = w*h;
            float area1 = (sorted[i].x2-sorted[i].x1+1)*(sorted[i].y2-sorted[i].y1+1);
            float area2 = (sorted[j].x2-sorted[j].x1+1)*(sorted[j].y2-sorted[j].y1+1);
            float iou = inter / (area1 + area2 - inter);
            if (iou > iou_th) removed[j]=1;
        }
    }
    return keep;
}

std::vector<Det> postprocess(const float* feat, int fh, int fw,
                             int orig_w, int orig_h, bool is_nchw,
                             float conf_th=0.65f) {
    std::vector<Det> preds;
    int C = 5 + NUM_CLASSES;
    for (int h=0; h<fh; ++h){
        for (int w=0; w<fw; ++w){
            auto idx = h*fw + w;
            auto at = [&](int c)->float{
                return is_nchw ? feat[c*fh*fw + idx] : feat[idx*C + c];
            };
            float obj = at(0);
            float cls_score = at(5);
            int cls_id = 0;
            for (int c=1; c<NUM_CLASSES; ++c){
                float v = at(5+c);
                if (v > cls_score){ cls_score = v; cls_id = c; }
            }
            float score = std::pow(obj,0.6f) * std::pow(cls_score,0.4f);
            if (score < conf_th) continue;
            float x_off = tanh_fast(at(1));
            float y_off = tanh_fast(at(2));
            float bw = sigmoid(at(3));
            float bh = sigmoid(at(4));
            float cx = (w + x_off) / fw;
            float cy = (h + y_off) / fh;
            int x1 = int((cx - 0.5f*bw) * orig_w);
            int y1 = int((cy - 0.5f*bh) * orig_h);
            int x2 = int((cx + 0.5f*bw) * orig_w);
            int y2 = int((cy + 0.5f*bh) * orig_h);
            preds.push_back({x1,y1,x2,y2,score,cls_id});
        }
    }
    return preds;
}

int main(int argc, char** argv){
    bool use_ir = false;
    std::vector<std::string> pos;
    for (int i=1; i<argc; ++i){
        std::string a = argv[i];
        if (a=="--ir" || a=="--ir-image") { use_ir = true; continue; }
        pos.push_back(a);
    }
    std::string model_path = pos.size()>0 ? pos[0] : "cocoFastestDet_plus.rknn";
    std::string image_path = pos.size()>1 ? pos[1] : "3.jpg";
    std::string names_path = pos.size()>2 ? pos[2] : "category.names";
    int in_w = 480, in_h = 480;

    cv::Mat img;
    try{
        img = load_image(image_path, use_ir);
    }catch(const std::exception& e){
        std::cerr << e.what() << "\n";
        return -1;
    }

    std::vector<uint8_t> input_data;
    preprocess(img, in_w, in_h, input_data); // resized not used for restore since coords normalized back to orig

    rknn_context ctx = 0;
    if (rknn_init(&ctx, (void*)model_path.c_str(), 0, 0, nullptr) != RKNN_SUCC){
        std::cerr<<"rknn_init failed\n"; return -1;
    }
    rknn_input in;
    memset(&in,0,sizeof(in));
    in.index = 0;
    in.type = RKNN_TENSOR_UINT8;          // INT8模型输入
    in.size = input_data.size();
    in.fmt  = RKNN_TENSOR_NCHW;
    in.buf  = input_data.data();
    if (rknn_inputs_set(ctx, 1, &in) != RKNN_SUCC){
        std::cerr<<"inputs_set failed\n"; return -1;
    }
    if (rknn_run(ctx, nullptr) != RKNN_SUCC){
        std::cerr<<"rknn_run failed\n"; return -1;
    }

    rknn_input_output_num io_num;
    if (rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)) != RKNN_SUCC){
        std::cerr<<"query io num failed\n"; return -1;
    }
    uint32_t out_num = io_num.n_output;
    std::vector<rknn_output> outs(out_num);
    for (auto& o: outs){ o.want_float = 1; o.is_prealloc = 0; }
    rknn_outputs_get(ctx, out_num, outs.data(), nullptr);

    rknn_tensor_attr attr; memset(&attr,0,sizeof(attr)); attr.index=0;
    rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr));
    // output dims could be NCHW or NHWC; infer by where channel dimension equals C (9)
    int fh, fw; bool is_nchw;
    if (attr.n_dims == 4 && attr.dims[1] == 5 + NUM_CLASSES) { // NCHW
        fh = attr.dims[2]; fw = attr.dims[3]; is_nchw = true;
    } else if (attr.n_dims == 4 && attr.dims[3] == 5 + NUM_CLASSES) { // NHWC
        fh = attr.dims[1]; fw = attr.dims[2]; is_nchw = false;
    } else { // fallback assume NCHW
        fh = attr.dims[attr.n_dims-2];
        fw = attr.dims[attr.n_dims-1];
        is_nchw = true;
    }

    float* feat = static_cast<float*>(outs[0].buf);
    auto dets = postprocess(feat, fh, fw, img.cols, img.rows, is_nchw);
    dets = nms(dets, 0.45f);

    std::vector<std::string> names;
    std::ifstream f(names_path);
    for(std::string line; std::getline(f,line);) names.push_back(line);

    for (auto& d: dets){
        cv::rectangle(img, {d.x1,d.y1}, {d.x2,d.y2}, {0,255,255}, 2);
        std::string lbl = (d.cls < (int)names.size() ? names[d.cls] : std::to_string(d.cls));
        cv::putText(img, lbl + ":" + cv::format("%.2f", d.score),
                    {d.x1, d.y1-5}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {0,255,0}, 2);
    }
    cv::imwrite("result_rknn_cpp.jpg", img);
    std::cout << "saved result_rknn_cpp.jpg, dets=" << dets.size() << "\n";

    rknn_outputs_release(ctx, out_num, outs.data());
    rknn_destroy(ctx);
    return 0;
}
