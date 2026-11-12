#!/usr/bin/env python3
"""Run UltraFace RKNN models on device with RKNNLite."""

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np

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
        description="Run version-slim-320_simplified.rknn with RKNNLite."
    )
    parser.add_argument(
        "--model-path",
        default="models/rknn/version-slim-320_simplified.rknn",
        help="Path to the RKNN model.",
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
        default="detect_imgs_results_rknnlite",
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
        "--core-mask",
        default="auto",
        help="RKNNLite core mask: auto/0/1/2/0_1/0_1_2.",
    )
    parser.add_argument(
        "--input-format",
        default="auto",
        choices=["auto", "nhwc", "nchw"],
        help="Input layout for RKNNLite inference.",
    )
    parser.add_argument(
        "--manual-normalize",
        action="store_true",
        help="Apply (img - 127) / 128 in Python instead of relying on RKNN config.",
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


def preprocess(image_bgr, input_size, layout, manual_normalize):
    width, height = input_size
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (width, height))

    if manual_normalize:
        image = (image.astype(np.float32) - IMAGE_MEAN) / IMAGE_STD
    else:
        image = image.astype(np.uint8)

    if layout == "nchw":
        image = np.transpose(image, (2, 0, 1))
    return np.expand_dims(image, axis=0)


def normalize_output_shape(array, channel_dim, num_priors):
    array = np.asarray(array)

    if array.ndim == 3 and array.shape[-1] == channel_dim:
        return array
    if array.ndim == 3 and array.shape[1] == channel_dim and array.shape[2] == num_priors:
        return np.transpose(array, (0, 2, 1))

    if array.ndim == 2 and array.shape[-1] == channel_dim and array.shape[0] == num_priors:
        return np.expand_dims(array, axis=0)
    if array.ndim == 2 and array.shape[0] == channel_dim and array.shape[1] == num_priors:
        return np.expand_dims(array.T, axis=0)

    if array.ndim == 1 and array.size == num_priors * channel_dim:
        return array.reshape(1, num_priors, channel_dim)

    raise RuntimeError(
        f"Unexpected output shape {array.shape} for channel_dim={channel_dim}, num_priors={num_priors}"
    )


def split_outputs(outputs, num_priors):
    scores = None
    boxes = None
    errors = []

    for output in outputs:
        array = np.asarray(output)
        try:
            normalized = normalize_output_shape(array, 2, num_priors)
            if scores is None:
                scores = normalized
                continue
        except RuntimeError as exc:
            errors.append(str(exc))

        try:
            normalized = normalize_output_shape(array, 4, num_priors)
            if boxes is None:
                boxes = normalized
                continue
        except RuntimeError as exc:
            errors.append(str(exc))

    if scores is None or boxes is None:
        raise RuntimeError(
            "Failed to identify scores/boxes outputs from RKNN results. "
            f"Output shapes: {[np.asarray(output).shape for output in outputs]}. "
            f"Details: {errors}"
        )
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


def resolve_core_mask(rknn_lite, mask_name):
    mask_name = mask_name.lower()
    attr_map = {
        "auto": "NPU_CORE_AUTO",
        "0": "NPU_CORE_0",
        "1": "NPU_CORE_1",
        "2": "NPU_CORE_2",
        "0_1": "NPU_CORE_0_1",
        "0_1_2": "NPU_CORE_0_1_2",
    }
    attr_name = attr_map.get(mask_name)
    if attr_name is None:
        raise ValueError(f"Unsupported core mask: {mask_name}")
    if not hasattr(rknn_lite, attr_name):
        raise ValueError(f"RKNNLite does not support core mask '{mask_name}' on this platform")
    return getattr(rknn_lite, attr_name)


def run_inference(rknn_lite, image_bgr, input_size, layout, manual_normalize):
    tried_layouts = [layout] if layout != "auto" else ["nhwc", "nchw"]
    last_error = None

    for current_layout in tried_layouts:
        input_tensor = preprocess(image_bgr, input_size, current_layout, manual_normalize)
        try:
            try:
                outputs = rknn_lite.inference(inputs=[input_tensor], data_format=[current_layout])
            except TypeError:
                outputs = rknn_lite.inference(inputs=[input_tensor])
            return outputs, current_layout
        except Exception as exc:
            last_error = exc
            print(f"inference fallback: layout '{current_layout}' failed: {exc}")

    raise RuntimeError(f"RKNNLite inference failed for all layouts: {tried_layouts}") from last_error


def main():
    args = parse_args()

    try:
        from rknnlite.api import RKNNLite
    except ImportError as exc:
        raise SystemExit("Failed to import rknnlite.api. Install rknn-toolkit-lite2 on the board.") from exc

    input_size = parse_input_size(args.input_size)
    priors = generate_priors(input_size)
    num_priors = priors.shape[0]
    image_paths = collect_images(args.input)
    class_names = [line.strip() for line in Path(args.label_path).read_text().splitlines() if line.strip()]

    if not args.no_save:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    rknn_lite = RKNNLite()
    ret = rknn_lite.load_rknn(args.model_path)
    if ret != 0:
        raise RuntimeError(f"load_rknn failed with code {ret}")

    core_mask = resolve_core_mask(rknn_lite, args.core_mask)
    ret = rknn_lite.init_runtime(core_mask=core_mask)
    if ret != 0:
        raise RuntimeError(f"init_runtime failed with code {ret}")

    total_time_ms = 0.0
    processed = 0
    used_layout = None

    try:
        for image_path in image_paths:
            image_bgr = cv2.imread(str(image_path))
            if image_bgr is None:
                print(f"skip unreadable image: {image_path}")
                continue

            start = time.perf_counter()
            outputs, current_layout = run_inference(
                rknn_lite,
                image_bgr,
                input_size,
                args.input_format,
                args.manual_normalize,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            total_time_ms += elapsed_ms
            processed += 1
            used_layout = current_layout

            scores, raw_boxes = split_outputs(outputs, num_priors)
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

            print(f"{image_path.name}: {len(boxes)} faces, {elapsed_ms:.2f} ms, layout={current_layout}")
            annotated = annotate(image_bgr, boxes, labels, probs, class_names)

            if not args.no_save:
                output_path = Path(args.output_dir) / image_path.name
                cv2.imwrite(str(output_path), annotated)

            if args.show:
                cv2.imshow("ultraface_rknnlite", annotated)
                if cv2.waitKey(0) & 0xFF == ord("q"):
                    break
    finally:
        rknn_lite.release()

    if args.show:
        cv2.destroyAllWindows()

    if processed:
        avg_time_ms = total_time_ms / processed
        print(f"average inference time: {avg_time_ms:.2f} ms")
        if used_layout is not None:
            print(f"final input layout: {used_layout}")


if __name__ == "__main__":
    main()
