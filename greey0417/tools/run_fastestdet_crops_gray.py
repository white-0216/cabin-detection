#!/usr/bin/env python3
"""Batch crop persons from grayscale images using FastestDet ONNX.

Input directory structure (example):
  root/
    gray/  <-- grayscale images

For each image in ``gray/`` this script:
  1) Loads grayscale image as-is (no contrast stretch / CLAHE).
  2) Runs FastestDet ONNX on the grayscale converted to 3-channel BGR.
  3) Crops each bbox from the original grayscale image (before resizing),
     then saves crops under out_dir/gray.

Notes
-----
- Detection uses only the grayscale image.
- The FastestDet decode matches modules/FastestDet/src/infer_fastestdet_onnx.cpp
  (score pow, tanh offsets, sigmoid sizes, NMS 0.45 by default).

python tools/run_fastestdet_crops_gray.py \
  --model models/FastestDet/FastestDet.onnx \
  --labels modules/FastestDet/label.txt \
  --data-dir /home/xdu/智能座舱项目/Train/MobileNetV3/data/train \
  --img-subdir belt \
  --out-dir outputs/crops_gray \
  --conf 0.6 \

"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

TARGET_SIZE = 384


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FastestDet batch cropper (grayscale only)")
    p.add_argument("--model", required=True, help="Path to FastestDet ONNX file")
    p.add_argument("--labels", required=True, help="Path to labels.txt (class per line)")
    p.add_argument("--data-dir", required=True, help="Root folder containing gray/")
    p.add_argument("--out-dir", required=True, help="Output directory for crops (gray)")
    p.add_argument("--img-subdir", default="gray", help="Subfolder name containing images")
    p.add_argument("--conf", type=float, default=0.30, help="Confidence threshold")
    p.add_argument("--nms", type=float, default=0.45, help="NMS IoU threshold")
    p.add_argument("--person-class", type=int, default=0, help="Class id treated as person")
    p.add_argument("--use-int8", action="store_true", help="Use uint8 input path")
    p.add_argument(
        "--provider",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Execution provider: cpu or cuda",
    )
    return p.parse_args()


def load_labels(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def preprocess_bgr(bgr: np.ndarray, use_int8: bool) -> np.ndarray:
    if use_int8:
        chw = bgr.transpose(2, 0, 1).astype(np.uint8)
    else:
        chw = bgr.transpose(2, 0, 1).astype(np.float32) / 255.0
    return chw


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
    target_h, target_w = image_bgr.shape[0], image_bgr.shape[1]
    if target_h != input_h or target_w != input_w:
        infer_bgr = cv2.resize(image_bgr, (input_w, input_h), interpolation=cv2.INTER_AREA)
    else:
        infer_bgr = image_bgr
    chw = preprocess_bgr(infer_bgr, use_int8)
    input_name = session.get_inputs()[0].name
    ort_inputs = {input_name: chw[np.newaxis, ...]}
    outputs = session.run(None, ort_inputs)
    feat = outputs[0].squeeze()  # (C,H,W)
    boxes = decode_fastestdet(feat, input_w, input_h, conf)
    if target_h != input_h or target_w != input_w:
        sx = target_w / float(input_w)
        sy = target_h / float(input_h)
        scaled: List[Tuple[int, int, int, int, float, int]] = []
        for x1, y1, x2, y2, score, cls_id in boxes:
            scaled.append(
                (
                    int(round(x1 * sx)),
                    int(round(y1 * sy)),
                    int(round(x2 * sx)),
                    int(round(y2 * sy)),
                    score,
                    cls_id,
                )
            )
        boxes = scaled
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


def read_gray(path: Path) -> np.ndarray:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        gray = np.array(Image.open(path).convert("L"))
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    subdir = args.img_subdir
    datasets: list[tuple[str, Path]] = []
    single = data_dir / subdir
    if single.is_dir():
        datasets.append((data_dir.name, single))
    else:
        for sub in sorted(p for p in data_dir.iterdir() if p.is_dir()):
            img_path = sub / subdir
            if img_path.is_dir():
                datasets.append((sub.name, img_path))
    if not datasets:
        raise FileNotFoundError(f"No {subdir}/ directories found under {data_dir}")

    labels = load_labels(args.labels)
    person_cls = args.person_class
    print(f"Loaded {len(labels)} labels; person class id = {person_cls}")

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.provider == "cuda" else ["CPUExecutionProvider"]
    session = ort.InferenceSession(args.model, providers=providers)

    for dataset_name, img_dir in datasets:
        out_dir = Path(args.out_dir) / subdir / dataset_name
        img_files = sorted([p for p in img_dir.iterdir() if p.is_file()])
        total = len(img_files)
        print(f"[{dataset_name}] Found {total} gray images")
        for idx, img_path in enumerate(img_files, 1):
            base = img_path.stem
            try:
                gray = read_gray(img_path)
                gray = cv2.resize(gray, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
                bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

                dets = run_fastestdet(session, bgr, args.conf, args.nms, args.use_int8)
                dets = [d for d in dets if d[5] == person_cls]

                kept = 0
                for (x1, y1, x2, y2, _, _) in dets:
                    if not bbox_valid(x1, y1, x2, y2):
                        continue
                    cx = 0.5 * (x1 + x2)
                    side = split_driver_passenger(cx, gray.shape[1])
                    save_crop(
                        gray,
                        (x1, y1, x2, y2),
                        out_dir / side / f"{base}_gray_{kept:02d}.png",
                    )
                    kept += 1

                print(f"[{dataset_name} gray {idx}/{total}] {base}: {kept} persons")
            except Exception as e:
                print(f"[{dataset_name} gray {idx}/{total}] {base}: error {e}")


if __name__ == "__main__":
    main()
