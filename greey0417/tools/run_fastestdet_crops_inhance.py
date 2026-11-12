#!/usr/bin/env python3
"""Batch crop persons from IR images using FastestDet ONNX.

Input directory structure (example):
  root/
    ir/  <-- raw IR images

For each image in ``ir/`` this script:
  1) Loads IR (unchanged) and applies the preprocessing pipeline from color_inhance.py.
  2) Runs FastestDet ONNX on the processed IR (3-channel BGR) to get bboxes.
  3) Crops each bbox from the processed IR *before* any model resizing, then
     saves crops under out_dir/ir.

Notes
-----
- Detection uses only the IR image.
- The FastestDet decode matches modules/FastestDet/src/infer_fastestdet_onnx.cpp
  (score pow, tanh offsets, sigmoid sizes, NMS 0.45 by default).


python tools/run_fastestdet_crops_inhance.py \
  --model models/FastestDet/FastestDet.onnx \
  --labels modules/FastestDet/label.txt \
  --data-dir /home/xdu/演示资料/单目深度估计/Lite-Mono/extracted_batch/lushang/ \
  --out-dir outputs/crops \
  --conf 0.75 \
  --provider cuda



"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

# Import the preprocessing pipeline from color_inhance.py
from color_inhance import ir_preprocess_pipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FastestDet batch cropper (IR only)")
    p.add_argument("--model", required=True, help="Path to FastestDet ONNX file")
    p.add_argument("--labels", required=True, help="Path to labels.txt (class per line)")
    p.add_argument("--data-dir", required=True, help="Root folder containing ir/")
    p.add_argument("--out-dir", required=True, help="Output directory for crops (ir)")
    p.add_argument("--conf", type=float, default=0.30, help="Confidence threshold")
    p.add_argument("--nms", type=float, default=0.45, help="NMS IoU threshold")
    p.add_argument("--person-class", type=int, default=0, help="Class id treated as person")
    p.add_argument("--use-int8", action="store_true", help="Use uint8 input path")
    p.add_argument("--provider", choices=["cpu", "cuda"], default="cpu",
                   help="Execution provider: cpu or cuda")
    return p.parse_args()


def load_labels(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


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
    # feat shape: (C, H, W)
    C, H, W = feat.shape
    if C < 5:
        return []
    boxes: List[Tuple[int, int, int, int, float, int]] = []
    # obj at 0, offsets 1/2, bw/bh 3/4, classes from 5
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
    in_shape = session.get_inputs()[0].shape  # e.g. [1,3,H,W]
    _, _, input_h, input_w = in_shape
    _, chw = preprocess_bgr(image_bgr, input_w, input_h, use_int8)
    input_name = session.get_inputs()[0].name
    ort_inputs = {input_name: chw[np.newaxis, ...]}
    outputs = session.run(None, ort_inputs)
    feat = outputs[0].squeeze()  # (C,H,W)
    boxes = decode_fastestdet(feat, image_bgr.shape[1], image_bgr.shape[0], conf)
    return nms(boxes, nms_th)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clamp_box(box: Tuple[int, int, int, int], w: int, h: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def save_crop(img: np.ndarray, box: Tuple[int, int, int, int], path: Path) -> None:
    x1, y1, x2, y2 = clamp_box(box, img.shape[1], img.shape[0])
    crop = img[y1 : y2 + 1, x1 : x2 + 1]
    ensure_dir(path.parent)
    cv2.imwrite(str(path), crop)


def split_driver_passenger(cx: float, img_w: int) -> str:
    # image left = passenger, right = driver
    return "passenger" if cx < (img_w * 0.5) else "driver"


def bbox_valid(x1: int, y1: int, x2: int, y2: int) -> bool:
    w = x2 - x1
    h = y2 - y1
    area = w * h
    if area > 70000 or area < 10000:
        return False
    if w > 200:
        return False
    return True


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    datasets: list[tuple[str, Path]] = []
    single_ir = data_dir / "ir"
    if single_ir.is_dir():
        datasets.append((data_dir.name, single_ir))
    else:
        for sub in sorted(p for p in data_dir.iterdir() if p.is_dir()):
            ir_path = sub / "ir"
            if ir_path.is_dir():
                datasets.append((sub.name, ir_path))
    if not datasets:
        raise FileNotFoundError(f"No ir/ directories found under {data_dir}")

    labels = load_labels(args.labels)
    person_cls = args.person_class
    print(f"Loaded {len(labels)} labels; person class id = {person_cls}")

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.provider == "cuda" else ["CPUExecutionProvider"]
    session = ort.InferenceSession(args.model, providers=providers)

    for dataset_name, ir_dir in datasets:
        out_ir_dir = Path(args.out_dir) / "ir" / dataset_name
        ir_files = sorted([p for p in ir_dir.iterdir() if p.is_file()])
        total_ir = len(ir_files)
        print(f"[{dataset_name}] Found {total_ir} IR images")
        for idx, ir_path in enumerate(ir_files, 1):
            base = ir_path.stem
            try:
                ir_raw = cv2.imread(str(ir_path), cv2.IMREAD_UNCHANGED)
                if ir_raw is None:
                    ir_raw = np.array(Image.open(ir_path))

                # 使用 color_inhance.py 中的预处理流程
                ir_processed = ir_preprocess_pipeline(ir_raw)
                ir_bgr = cv2.cvtColor(ir_processed, cv2.COLOR_GRAY2BGR)

                dets = run_fastestdet(session, ir_bgr, args.conf, args.nms, args.use_int8)
                dets = [d for d in dets if d[5] == person_cls]

                kept = 0
                for j, (x1, y1, x2, y2, _, _) in enumerate(dets):
                    if not bbox_valid(x1, y1, x2, y2):
                        continue
                    cx = 0.5 * (x1 + x2)
                    side = split_driver_passenger(cx, ir_processed.shape[1])
                    save_crop(
                        ir_processed,
                        (x1, y1, x2, y2),
                        out_ir_dir / side / f"{base}_ir_{kept:02d}.png",
                    )
                    kept += 1

                print(f"[{dataset_name} IR {idx}/{total_ir}] {base}: {kept} persons")
            except Exception as e:
                print(f"[{dataset_name} IR {idx}/{total_ir}] {base}: error {e}")


if __name__ == "__main__":
    main()