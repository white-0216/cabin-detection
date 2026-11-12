#!/usr/bin/env python3
"""Test UltraFace simplified ONNX models with local postprocessing."""

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

import vision.utils.box_utils_numpy as box_utils


IMAGE_MEAN = np.array([127, 127, 127], dtype=np.float32)
IMAGE_STD = 128.0
IOU_THRESHOLD = 0.3
CENTER_VARIANCE = 0.1
SIZE_VARIANCE = 0.2
MIN_BOXES = [[10, 16, 24], [32, 48], [64, 96], [128, 192, 256]]
STRIDES = [8, 16, 32, 64]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Test version-slim-320_simplified.onnx with decode + NMS."
    )
    parser.add_argument(
        "--model-path",
        default="models/onnx/version-slim-320_simplified.onnx",
        help="Path to a simplified UltraFace ONNX model.",
    )
    parser.add_argument(
        "--label-path",
        default="models/voc-model-labels.txt",
        help="Path to the label file.",
    )
    parser.add_argument(
        "--input",
        default="imgs",
        help="Image file or directory to test.",
    )
    parser.add_argument(
        "--output-dir",
        default="detect_imgs_results_onnx_simplified",
        help="Directory used to save annotated images.",
    )
    parser.add_argument(
        "--input-size",
        default="320,240",
        help="Model input size in 'width,height' format.",
    )
    parser.add_argument(
        "--threshold",
        default=0.7,
        type=float,
        help="Confidence threshold.",
    )
    parser.add_argument(
        "--iou-threshold",
        default=IOU_THRESHOLD,
        type=float,
        help="NMS IoU threshold.",
    )
    parser.add_argument(
        "--candidate-size",
        default=200,
        type=int,
        help="Number of top boxes to keep before NMS.",
    )
    parser.add_argument(
        "--top-k",
        default=-1,
        type=int,
        help="Keep top-k results after NMS. Use -1 to keep all.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display images while running.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save annotated images.",
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["CPUExecutionProvider"],
        help="onnxruntime execution providers.",
    )
    return parser.parse_args()


def parse_input_size(text):
    width, height = [int(v.strip()) for v in text.split(",")]
    return width, height


def generate_priors(image_size, min_boxes=MIN_BOXES, strides=STRIDES):
    width, height = image_size
    feature_map_w_h_list = []
    for size in (width, height):
        feature_map_w_h_list.append([math.ceil(size / stride) for stride in strides])

    priors = []
    for index in range(len(strides)):
        scale_w = width / strides[index]
        scale_h = height / strides[index]
        for y in range(feature_map_w_h_list[1][index]):
            for x in range(feature_map_w_h_list[0][index]):
                x_center = (x + 0.5) / scale_w
                y_center = (y + 0.5) / scale_h
                for min_box in min_boxes[index]:
                    priors.append(
                        [
                            x_center,
                            y_center,
                            min_box / width,
                            min_box / height,
                        ]
                    )
    priors = np.asarray(priors, dtype=np.float32)
    return np.clip(priors, 0.0, 1.0)


def collect_images(path_text):
    path = Path(path_text)
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    if path.is_file():
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image suffix: {path.suffix}")
        return [path]
    return sorted(
        p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def preprocess(image_bgr, input_size):
    width, height = input_size
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (width, height))
    image = (image.astype(np.float32) - IMAGE_MEAN) / IMAGE_STD
    image = np.transpose(image, (2, 0, 1))
    return np.expand_dims(image, axis=0).astype(np.float32)


def split_outputs(session, outputs):
    scores = None
    boxes = None
    for meta, output in zip(session.get_outputs(), outputs):
        name = meta.name.lower()
        if "score" in name or "conf" in name:
            scores = output
        elif "box" in name or "loc" in name:
            boxes = output

    if scores is None or boxes is None:
        for output in outputs:
            if output.ndim >= 2 and output.shape[-1] == 2 and scores is None:
                scores = output
            elif output.ndim >= 2 and output.shape[-1] == 4 and boxes is None:
                boxes = output

    if scores is None or boxes is None:
        raise RuntimeError("Failed to identify scores/boxes outputs from the ONNX model.")

    if scores.ndim == 2:
        scores = np.expand_dims(scores, axis=0)
    if boxes.ndim == 2:
        boxes = np.expand_dims(boxes, axis=0)
    return scores, boxes


def decode_boxes(raw_boxes, priors):
    boxes = box_utils.convert_locations_to_boxes(
        raw_boxes,
        priors,
        CENTER_VARIANCE,
        SIZE_VARIANCE,
    )
    return box_utils.center_form_to_corner_form(boxes)


def predict(width, height, confidences, boxes, prob_threshold, iou_threshold, top_k, candidate_size):
    boxes = boxes[0]
    confidences = confidences[0]
    picked_box_probs = []
    picked_labels = []

    for class_index in range(1, confidences.shape[1]):
        probs = confidences[:, class_index]
        mask = probs > prob_threshold
        probs = probs[mask]
        if probs.shape[0] == 0:
            continue

        subset_boxes = boxes[mask, :]
        box_probs = np.concatenate([subset_boxes, probs.reshape(-1, 1)], axis=1)
        box_probs = box_utils.hard_nms(
            box_probs,
            iou_threshold=iou_threshold,
            top_k=top_k,
            candidate_size=candidate_size,
        )
        picked_box_probs.append(box_probs)
        picked_labels.extend([class_index] * box_probs.shape[0])

    if not picked_box_probs:
        return np.empty((0, 4), dtype=np.int32), np.array([]), np.array([])

    picked_box_probs = np.concatenate(picked_box_probs)
    picked_box_probs[:, 0] *= width
    picked_box_probs[:, 1] *= height
    picked_box_probs[:, 2] *= width
    picked_box_probs[:, 3] *= height
    return (
        picked_box_probs[:, :4].astype(np.int32),
        np.asarray(picked_labels),
        picked_box_probs[:, 4],
    )


def annotate(image_bgr, boxes, labels, probs, class_names):
    annotated = image_bgr.copy()
    for box, label_id, prob in zip(boxes, labels, probs):
        x1, y1, x2, y2 = box.tolist()
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{class_names[label_id]}: {prob:.2f}"
        cv2.putText(
            annotated,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return annotated


def main():
    args = parse_args()
    input_size = parse_input_size(args.input_size)
    priors = generate_priors(input_size)
    image_paths = collect_images(args.input)
    class_names = [line.strip() for line in Path(args.label_path).read_text().splitlines() if line.strip()]

    if not args.no_save:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    session = ort.InferenceSession(args.model_path, providers=args.providers)
    input_name = session.get_inputs()[0].name

    total_time_ms = 0.0
    processed = 0
    for image_path in image_paths:
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            print(f"skip unreadable image: {image_path}")
            continue

        input_tensor = preprocess(image_bgr, input_size)
        start = time.perf_counter()
        outputs = session.run(None, {input_name: input_tensor})
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        total_time_ms += elapsed_ms
        processed += 1

        scores, raw_boxes = split_outputs(session, outputs)
        decoded_boxes = decode_boxes(raw_boxes, priors)
        boxes, labels, probs = predict(
            image_bgr.shape[1],
            image_bgr.shape[0],
            scores,
            decoded_boxes,
            args.threshold,
            args.iou_threshold,
            args.top_k,
            args.candidate_size,
        )

        print(f"{image_path.name}: {len(boxes)} faces, {elapsed_ms:.2f} ms")
        annotated = annotate(image_bgr, boxes, labels, probs, class_names)

        if not args.no_save:
            output_path = Path(args.output_dir) / image_path.name
            cv2.imwrite(str(output_path), annotated)

        if args.show:
            cv2.imshow("ultraface_simplified_onnx", annotated)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break

    if args.show:
        cv2.destroyAllWindows()

    if processed:
        avg_time_ms = total_time_ms / processed
        print(f"average inference time: {avg_time_ms:.2f} ms")


if __name__ == "__main__":
    main()
'''
cd /home/xdu/智能座舱项目/Train/Face-Detector-1MB-master
python3 test_ultraface_simplified_onnx.py --input imgs --show



'''