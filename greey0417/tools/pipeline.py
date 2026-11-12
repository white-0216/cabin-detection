#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

# -----------------------------
# FastestDet 相关函数（来自 run_fastestdet_crops.py）
# -----------------------------

def load_labels(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def contrast_stretch_percentile(ir: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0) -> np.ndarray:
    """Percentile stretch to uint8 grayscale."""
    if ir is None or ir.size == 0:
        raise ValueError("IR image is empty")
    ir_f = ir.astype(np.float32)
    lo = np.percentile(ir_f, lo_pct)
    hi = np.percentile(ir_f, hi_pct)
    if hi - lo < 1e-6:
        raise ValueError("IR image has near-constant intensity; stretch failed")
    ir_norm = (ir_f - lo) / (hi - lo)
    ir_norm = np.clip(ir_norm, 0.0, 1.0)
    ir_u8 = (ir_norm * 255.0).astype(np.uint8)
    return ir_u8

def apply_clahe(gray: np.ndarray, clip_limit: float, grid: int) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid))
    return clahe.apply(gray)

def preprocess_bgr(bgr: np.ndarray, input_w: int, input_h: int, use_int8: bool) -> Tuple[np.ndarray, np.ndarray]:
    resized = cv2.resize(bgr, (input_w, input_h), interpolation=cv2.INTER_AREA)
    if use_int8:
        chw = resized.transpose(2, 0, 1).astype(np.uint8)
    else:
        chw = resized.transpose(2, 0, 1).astype(np.float32) / 255.0
    return resized, chw

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))

def tanh_fast(x: np.ndarray) -> np.ndarray:
    return 2.0 / (1.0 + np.exp(-2.0 * x)) - 1.0

def nms(boxes: List[Tuple[int, int, int, int, float, int]], iou_th: float) -> List[Tuple[int, int, int, int, float, int]]:
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[4], reverse=True)
    keep: List[Tuple[int, int, int, int, float, int]] = []
    suppressed = [False] * len(boxes)
    for i, b in enumerate(boxes):
        if suppressed[i]:
            continue
        keep.append(b)
        x1, y1, x2, y2, _, _ = b
        area1 = (x2 - x1 + 1) * (y2 - y1 + 1)
        for j in range(i + 1, len(boxes)):
            if suppressed[j]:
                continue
            xx1 = max(x1, boxes[j][0])
            yy1 = max(y1, boxes[j][1])
            xx2 = min(x2, boxes[j][2])
            yy2 = min(y2, boxes[j][3])
            w = max(0, xx2 - xx1 + 1)
            h = max(0, yy2 - yy1 + 1)
            inter = w * h
            area2 = (boxes[j][2] - boxes[j][0] + 1) * (boxes[j][3] - boxes[j][1] + 1)
            iou = inter / float(area1 + area2 - inter)
            if iou > iou_th:
                suppressed[j] = True
    return keep

def decode_fastestdet(feat: np.ndarray, img_w: int, img_h: int, conf_th: float) -> List[Tuple[int, int, int, int, float, int]]:
    C, H, W = feat.shape
    if C < 5:
        return []
    boxes: List[Tuple[int, int, int, int, float, int]] = []
    for h in range(H):
        for w in range(W):
            idx = (slice(None), h, w)
            obj = feat[idx][0]
            cls_scores = feat[idx][5:]
            cls_id = int(np.argmax(cls_scores)) if cls_scores.size > 0 else 0
            cls_score = cls_scores[cls_id] if cls_scores.size > 0 else 1.0
            score = pow(obj, 0.6) * pow(cls_score, 0.4)
            if score < conf_th:
                continue
            x_off = tanh_fast(feat[idx][1])
            y_off = tanh_fast(feat[idx][2])
            bw = sigmoid(feat[idx][3])
            bh = sigmoid(feat[idx][4])
            cx = (w + x_off) / W
            cy = (h + y_off) / H
            x1 = int((cx - 0.5 * bw) * img_w)
            y1 = int((cy - 0.5 * bh) * img_h)
            x2 = int((cx + 0.5 * bw) * img_w)
            y2 = int((cy + 0.5 * bh) * img_h)
            boxes.append((x1, y1, x2, y2, float(score), cls_id))
    return boxes

def run_fastestdet(session: ort.InferenceSession, image_bgr: np.ndarray, conf: float, nms_th: float,
                   use_int8: bool) -> List[Tuple[int, int, int, int, float, int]]:
    in_shape = session.get_inputs()[0].shape
    _, _, input_h, input_w = in_shape
    _, chw = preprocess_bgr(image_bgr, input_w, input_h, use_int8)
    input_name = session.get_inputs()[0].name
    ort_inputs = {input_name: chw[np.newaxis, ...]}
    outputs = session.run(None, ort_inputs)
    feat = outputs[0].squeeze()
    boxes = decode_fastestdet(feat, image_bgr.shape[1], image_bgr.shape[0], conf)
    # print(f"[DEBUG] Raw detections before NMS: {len(boxes)}")
    boxes = nms(boxes, nms_th)
    # print(f"[DEBUG] Raw detections after NMS: {len(boxes)}")
    return boxes

def point_in_roi(x: float, y: float, roi: Tuple[int, int, int, int]) -> bool:
    rx, ry, rw, rh = roi
    return rx <= x <= (rx + rw) and ry <= y <= (ry + rh)

def draw_roi(image: np.ndarray, roi: Tuple[int, int, int, int], label: str, color: Tuple[int, int, int]) -> None:
    x, y, w, h = roi
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
    cv2.putText(image, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

def select_seat_rois(image_bgr: np.ndarray, image_name: str) -> Dict[str, Tuple[int, int, int, int]]:
    driver_preview = image_bgr.copy()
    cv2.putText(
        driver_preview,
        f"Select DRIVER region on {image_name}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    driver_roi = tuple(int(v) for v in cv2.selectROI("Select Driver ROI", driver_preview, showCrosshair=True, fromCenter=False))
    if driver_roi[2] <= 0 or driver_roi[3] <= 0:
        cv2.destroyAllWindows()
        raise ValueError("Driver ROI selection cancelled")

    passenger_preview = image_bgr.copy()
    draw_roi(passenger_preview, driver_roi, "driver", (0, 255, 0))
    cv2.putText(
        passenger_preview,
        f"Select PASSENGER region on {image_name}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    passenger_roi = tuple(int(v) for v in cv2.selectROI("Select Passenger ROI", passenger_preview, showCrosshair=True, fromCenter=False))
    cv2.destroyAllWindows()
    if passenger_roi[2] <= 0 or passenger_roi[3] <= 0:
        raise ValueError("Passenger ROI selection cancelled")

    return {
        "driver": driver_roi,
        "passenger": passenger_roi,
    }

def show_detection_preview(
    image_bgr: np.ndarray,
    image_name: str,
    detections: List[Tuple[int, int, int, int, float, int]],
    selected_by_side: Dict[str, Tuple[int, int, int, int, int]],
    seat_rois: Dict[str, Tuple[int, int, int, int]],
) -> bool:
    preview = image_bgr.copy()
    draw_roi(preview, seat_rois["driver"], "driver roi", (0, 255, 0))
    draw_roi(preview, seat_rois["passenger"], "passenger roi", (0, 255, 255))

    selected_side_by_idx = {value[0]: side for side, value in selected_by_side.items()}
    for idx, (x1, y1, x2, y2, score, _) in enumerate(detections):
        side = selected_side_by_idx.get(idx)
        color = (255, 0, 0)
        thickness = 2
        if side == "driver":
            color = (0, 255, 0)
            thickness = 3
        elif side == "passenger":
            color = (0, 255, 255)
            thickness = 3

        cv2.rectangle(preview, (x1, y1), (x2, y2), color, thickness)
        cx = int(round(0.5 * (x1 + x2)))
        cy = int(round(0.5 * (y1 + y2)))
        cv2.circle(preview, (cx, cy), 4, (0, 0, 255), -1)

        label = f"{idx}:{score:.2f}"
        if side is not None:
            label = f"{side} {label}"
        cv2.putText(
            preview,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        preview,
        f"{image_name} det={len(detections)}  q/esc to quit",
        (20, preview.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imshow("Pipeline Detections", preview)
    key = cv2.waitKey(1) & 0xFF
    return key not in (27, ord("q"))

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

    def preprocess(self, image, bbox):
        x1, y1, x2, y2 = map(int, bbox)
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        center_x = x1 + bbox_w / 2
        center_y = y1 + bbox_h / 2
        pad_w = bbox_w * 1.5
        pad_h = bbox_h * 1.5
        ratio = max(pad_w / self.input_shape[1], pad_h / self.input_shape[0]) * 200.0
        trans_ratio = 200.0 / ratio
        affine_mat = cv2.getRotationMatrix2D((center_x, center_y), 0, trans_ratio)
        affine_mat[0, 2] += self.input_shape[1] * 0.5 - center_x
        affine_mat[1, 2] += self.input_shape[0] * 0.5 - center_y
        warped = cv2.warpAffine(image, affine_mat, self.input_shape[::-1],
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                borderValue=(0, 0, 0))
        warped = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB).astype(np.float32)
        normalized = (warped - self.mean) / self.std
        input_tensor = np.transpose(normalized, (2, 0, 1))[np.newaxis, ...]
        return input_tensor

    def postprocess(self, simcc_x, simcc_y, center, ratio):
        joint_num = simcc_x.shape[1]
        extend_width = simcc_x.shape[2]
        extend_height = simcc_y.shape[2]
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
                orig_x = pose_x / ratio + center[0] - self.input_shape[1] * 0.5 / ratio
                orig_y = pose_y / ratio + center[1] - self.input_shape[0] * 0.5 / ratio
                keypoints.append((orig_x, orig_y))
            else:
                keypoints.append((np.nan, np.nan))
        return keypoints

    def estimate_pose(self, image, bbox):
        input_tensor = self.preprocess(image, bbox)
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        simcc_x, simcc_y = outputs
        x1, y1, x2, y2 = map(int, bbox)
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        pad_w = bbox_w * 1.5
        pad_h = bbox_h * 1.5
        ratio = max(pad_w / self.input_shape[1], pad_h / self.input_shape[0]) * 200.0
        trans_ratio = 200.0 / ratio
        keypoints = self.postprocess(simcc_x, simcc_y, center, trans_ratio)
        return keypoints

# -----------------------------
# 主流程
# -----------------------------
def validate_bbox(x1: int, y1: int, x2: int, y2: int) -> Tuple[bool, str]:
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        return False, f"non-positive box size w={w}, h={h}"
    area = w * h
    # if area < 3000:
    #     return False, f"area too small: {area}"
    # if area > 200000:
    #     return False, f"area too large: {area}"
    # if w > 400:
    #     return False, f"width too large: {w}"
    return True, ""

def list_image_files(data_dir: Path) -> List[Path]:
    supported_suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    return sorted(
        path for path in data_dir.iterdir()
        if path.is_file() and path.suffix.lower() in supported_suffixes
    )

def prepare_pipeline_image(ir_raw: np.ndarray) -> np.ndarray:
    if ir_raw.ndim == 3 and ir_raw.shape[2] == 3:
        return ir_raw
    if ir_raw.ndim == 2 or (ir_raw.ndim == 3 and ir_raw.shape[2] == 1):
        ir_gray = ir_raw if ir_raw.ndim == 2 else ir_raw[:, :, 0]
        ir_stretched = contrast_stretch_percentile(ir_gray, 2.0, 98.0)
        return cv2.cvtColor(ir_stretched, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"Unsupported image shape {ir_raw.shape}")

def main():
    parser = argparse.ArgumentParser(description="FastestDet + RTMPose Pipeline")
    parser.add_argument("--fastestdet-model", required=True, help="Path to FastestDet ONNX model")
    parser.add_argument("--rtmpose-model", required=True, help="Path to RTMPose ONNX model")
    parser.add_argument("--labels", required=True, help="Path to labels.txt")
    parser.add_argument("--data-dir", required=True, help="Directory containing IR images")
    parser.add_argument("--out-dir", required=True, help="Output directory for results")
    parser.add_argument("--conf", type=float, default=0.3, help="Detection confidence threshold")
    parser.add_argument("--nms", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--person-class", type=int, default=3, help="Person class ID")
    args = parser.parse_args()

    # 加载模型和标签
    fastestdet_session = ort.InferenceSession(args.fastestdet_model)
    rtmpose = RTMPose(args.rtmpose_model)
    labels = load_labels(args.labels)
    person_cls = args.person_class

    # 遍历数据目录
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_files = list_image_files(data_dir)

    if not image_files:
        print(f"[WARNING] No supported image files found in: {data_dir}")
        return

    try:
        first_raw = cv2.imread(str(image_files[0]), cv2.IMREAD_UNCHANGED)
        if first_raw is None:
            raise ValueError(f"Failed to load image: {image_files[0].name}")
        first_bgr = prepare_pipeline_image(first_raw)
        seat_rois = select_seat_rois(first_bgr, image_files[0].name)
        print(f"[INFO] Selected driver ROI: {seat_rois['driver']}")
        print(f"[INFO] Selected passenger ROI: {seat_rois['passenger']}")
    except Exception as e:
        print(f"[ERROR] Failed to select seat ROIs: {e}")
        return

    stop_requested = False
    for ir_path in image_files:
        try:
            print(f"[DEBUG] Processing image: {ir_path.name}")
            ir_raw = cv2.imread(str(ir_path), cv2.IMREAD_UNCHANGED)
            if ir_raw is None:
                print(f"[ERROR] Failed to load image: {ir_path.name}")
                continue

            ir_bgr = prepare_pipeline_image(ir_raw)

            detections = run_fastestdet(fastestdet_session, ir_bgr, args.conf, args.nms, False)
            detections = [d for d in detections if d[5] == person_cls]
            print(f"[DEBUG] Detections found: {len(detections)}")

            selected_by_side = {}
            for idx, (x1, y1, x2, y2, score, cls_id) in enumerate(detections):
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                matched_sides = [side for side, roi in seat_rois.items() if point_in_roi(cx, cy, roi)]
                if len(matched_sides) != 1:
                    print(
                        f"[DEBUG] Skip bbox {idx}: "
                        f"({x1}, {y1}, {x2}, {y2}), score={score:.3f}, "
                        f"center=({cx:.1f}, {cy:.1f}) not in a unique seat ROI"
                    )
                    continue

                side = matched_sides[0]
                valid, reason = validate_bbox(x1, y1, x2, y2)
                if not valid:
                    print(
                        f"[DEBUG] Skip {side} bbox {idx}: "
                        f"({x1}, {y1}, {x2}, {y2}), score={score:.3f}, reason={reason}"
                    )
                    continue

                if side in selected_by_side:
                    continue

                selected_by_side[side] = (idx, x1, y1, x2, y2)
                print(f"[DEBUG] Select {side} bbox {idx}: ({x1}, {y1}, {x2}, {y2}), score={score:.3f}")

                if len(selected_by_side) == 2:
                    break

            if not show_detection_preview(ir_bgr, ir_path.name, detections, selected_by_side, seat_rois):
                print("[INFO] Processing interrupted by user")
                stop_requested = True
                break

            if not selected_by_side:
                print(f"[WARNING] No valid driver/passenger bbox after filtering: {ir_path.name}")
                continue

            for side in ("driver", "passenger"):
                selected = selected_by_side.get(side)
                if selected is None:
                    print(f"[WARNING] No valid {side} bbox: {ir_path.name}")
                    continue

                idx, x1, y1, x2, y2 = selected
                bbox = [x1, y1, x2, y2]
                keypoints = rtmpose.estimate_pose(ir_bgr, bbox)

                # 不保存裁剪图
                crop = ir_bgr[y1:y2, x1:x2]
                output_path = out_dir / side / f"{ir_path.stem}_crop_{idx}.png"
                output_path.parent.mkdir(parents=True, exist_ok=True)

                # 提取上半身区域
                shoulder_indices = [5, 6]
                hip_indices = [11, 12]
                shoulder_points = [keypoints[i] for i in shoulder_indices if np.all(np.isfinite(keypoints[i]))]
                hip_points = [keypoints[i] for i in hip_indices if np.all(np.isfinite(keypoints[i]))]
                print(f"[DEBUG] {side} shoulder points: {len(shoulder_points)}, hip points: {len(hip_points)}")

                if len(shoulder_points) >= 2 and len(hip_points) >= 2:
                    x_coords = [p[0] for p in shoulder_points + hip_points]
                    y_coords = [p[1] for p in shoulder_points + hip_points]
                    upper_body_bbox = (
                        int(max(0, min(x_coords))-20),
                        int(max(0, min(y_coords))-20),
                        int(min(ir_bgr.shape[1], max(x_coords))+20),
                        int(min(ir_bgr.shape[0], max(y_coords))+20)
                    )
                    upper_body_crop = ir_bgr[upper_body_bbox[1]:upper_body_bbox[3], upper_body_bbox[0]:upper_body_bbox[2]]
                    output_path = out_dir / side / f"{ir_path.stem}_upper_body_{idx}.png"
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(output_path), upper_body_crop)
                    print(f"[INFO] Saved upper body crop ({side}): {output_path}")
                else:
                    print(f"[WARNING] Not enough keypoints for {side} bbox {idx}")
        except Exception as e:
            print(f"[ERROR] Error processing {ir_path.name}: {e}")

        if stop_requested:
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

'''
程序运行前会要求用户在第一张图上手动选择驾驶员和乘客的ROI区域，后续会自动处理目录下的所有图像并保存结果。用户可以按 'q' 键或 'Esc' 键随时中断处理。
处理红外原始图像：
python pipeline.py   \
    --fastestdet-model /home/xdu/智能座舱项目/DMS_OMS/dms-v1/models/FastestDet/cocoFastestDet_plus.onnx \
    --rtmpose-model /home/xdu/智能座舱项目/DMS_OMS/dms-v1/models/rtmpose/rtmpose-ort/rtmpose-mm/end2end.onnx   \
    --labels ../modules/FastestDet/label.txt  \
    --data-dir /home/xdu/智能座舱项目/单目深度估计/Lite-Mono/extracted_batch/0205夜晚/ir \
    --out-dir ./output/0205夜晚 \
    --conf 0.65

处理RGB图像：
python pipeline.py   \
    --fastestdet-model /home/xdu/智能座舱项目/DMS_OMS/dms-v1/models/FastestDet/cocoFastestDet_plus.onnx \
    --rtmpose-model /home/xdu/智能座舱项目/DMS_OMS/dms-v1/models/rtmpose/rtmpose-ort/rtmpose-mm/end2end.onnx   \
    --labels ../modules/FastestDet/label.txt  \
    --data-dir /home/xdu/智能座舱项目/Train/数据集/rgb_frames2 \
    --out-dir ./output/belt_img2    \
    --conf 0.65
'''
