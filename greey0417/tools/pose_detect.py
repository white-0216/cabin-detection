#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

# -----------------------------
# RTMPose 相关类（来自 rtmpose.py）
# -----------------------------

class RTMPose:
    def __init__(self, model_path):
        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]
        self.input_shape = (256, 192)
        self.mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        self.std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    def preprocess(self, image):
        """预处理整张图片"""
        resized = cv2.resize(image, self.input_shape[::-1], interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        normalized = (rgb - self.mean) / self.std
        input_tensor = np.transpose(normalized, (2, 0, 1))[np.newaxis, ...]
        return input_tensor

    def postprocess(self, simcc_x, simcc_y):
        """后处理关键点坐标"""
        joint_num = simcc_x.shape[1]
        keypoints = []
        for i in range(joint_num):
            x_probs = simcc_x[0, i]
            max_x_idx = np.argmax(x_probs)
            pose_x = max_x_idx / 2
            score_x = x_probs[max_x_idx]
            y_probs = simcc_y[0, i]
            max_y_idx = np.argmax(y_probs)
            pose_y = max_y_idx / 2
            score_y = y_probs[max_y_idx]
            score = min(score_x, score_y)
            if score > 0.3:
                keypoints.append((pose_x, pose_y))
            else:
                keypoints.append((np.nan, np.nan))
        return keypoints

    def estimate_pose(self, image):
        """对整张图片进行姿态估计"""
        input_tensor = self.preprocess(image)
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        simcc_x, simcc_y = outputs
        keypoints = self.postprocess(simcc_x, simcc_y)
        return keypoints

# -----------------------------
# 主流程
# -----------------------------

def main():
    parser = argparse.ArgumentParser(description="Direct Pose Estimation Pipeline (No Detection)")
    parser.add_argument("--rtmpose-model", required=True, help="Path to RTMPose ONNX model")
    parser.add_argument("--data-dir", required=True, help="Directory containing IR images")
    parser.add_argument("--out-dir", required=True, help="Output directory for results")
    args = parser.parse_args()

    # 加载 RTMPose 模型
    rtmpose = RTMPose(args.rtmpose_model)

    # 遍历数据目录
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for ir_path in data_dir.glob("*.png"):
        try:
            print(f"[DEBUG] Processing image: {ir_path.name}")
            ir_raw = cv2.imread(str(ir_path), cv2.IMREAD_UNCHANGED)
            if ir_raw is None:
                print(f"[ERROR] Failed to load image: {ir_path.name}")
                continue

            # 对整张图片进行姿态估计
            keypoints = rtmpose.estimate_pose(ir_raw)
            print(f"[DEBUG] Keypoints estimated: {len([k for k in keypoints if np.all(np.isfinite(k))])}")

            # 提取上半身区域
            shoulder_indices = [5, 6]  # 肩膀关键点索引
            hip_indices = [11, 12]     # 臀部关键点索引
            shoulder_points = [keypoints[i] for i in shoulder_indices if np.all(np.isfinite(keypoints[i]))]
            hip_points = [keypoints[i] for i in hip_indices if np.all(np.isfinite(keypoints[i]))]
            print(f"[DEBUG] Shoulder points: {len(shoulder_points)}, Hip points: {len(hip_points)}")

            if len(shoulder_points) >= 2 and len(hip_points) >= 2:
                x_coords = [p[0] for p in shoulder_points + hip_points]
                y_coords = [p[1] for p in shoulder_points + hip_points]
                upper_body_bbox = (
                    int(max(0, min(x_coords)) - 20),
                    int(max(0, min(y_coords)) - 20),
                    int(min(ir_raw.shape[1], max(x_coords)) + 20),
                    int(min(ir_raw.shape[0], max(y_coords)) + 20)
                )
                upper_body_crop = ir_raw[upper_body_bbox[1]:upper_body_bbox[3], upper_body_bbox[0]:upper_body_bbox[2]]

                # 保存上半身裁剪图
                output_path = out_dir / f"{ir_path.stem}_upper_body.png"
                output_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(output_path), upper_body_crop)
                print(f"[INFO] Saved upper body crop: {output_path}")
            else:
                print(f"[WARNING] Not enough keypoints for image: {ir_path.name}")

        except Exception as e:
            print(f"[ERROR] Error processing {ir_path.name}: {e}")

if __name__ == "__main__":
    main()
'''
python pose_detect.py \
    --rtmpose-model /home/xdu/智能座舱项目/DMS_OMS/models/rtmpose/rtmpose-ort/rtmpose-mm/end2end.onnx \
    --data-dir /home/xdu/智能座舱项目/Train/MobileNetV3/data/val/no_belt \
    --out-dir ./output/val/no_belt

'''