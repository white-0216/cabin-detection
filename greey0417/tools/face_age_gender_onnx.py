#!/usr/bin/env python3
"""Run UltraFace detection and age/gender classification with ONNX models."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError as exc:
    raise SystemExit(
        "onnxruntime is not installed for the current Python. "
        "Example: /home/xdu/anaconda3/envs/mmdeploy/bin/python "
        "tools/face_age_gender_onnx.py --input data/rgb"
    ) from exc


REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

ULTRAFACE_IMAGE_MEAN = 127.0
ULTRAFACE_IMAGE_STD = 128.0
ULTRAFACE_CENTER_VARIANCE = 0.1
ULTRAFACE_SIZE_VARIANCE = 0.2
ULTRAFACE_MIN_BOXES = (
    (10, 16, 24),
    (32, 48),
    (64, 96),
    (128, 192, 256),
)
ULTRAFACE_STRIDES = (8, 16, 32, 64)

# AGE_GENDER_MEAN = 0.42
# AGE_GENDER_STD = 0.26
# transforms.Normalize(mean=[0.3556], std=[0.2785]),
AGE_GENDER_MEAN = 0.3556
AGE_GENDER_STD = 0.2785
DEFAULT_AGE_LABELS = "0-6,8-16,18-100"
DEFAULT_GENDER_LABELS = "female,male"


@dataclass
class FaceDetection:
    x: int
    y: int
    w: int
    h: int
    score: float
    label_id: int = 1


@dataclass
class AgeGenderPrediction:
    age_index: int
    age_label: str
    age_prob: float
    gender_index: int
    gender_label: str
    gender_prob: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect faces and infer age/gender from ONNX models."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Image file or directory.",
    )
    parser.add_argument(
        "--face-model",
        default=str(
            REPO_ROOT / "models/Face-Detector-1MB-master/version-slim-320_simplified.onnx"
        ),
        help="UltraFace ONNX model path.",
    )
    parser.add_argument(
        "--age-gender-model",
        default=str(REPO_ROOT / "models/mobilenetv3/age-cls/age_gender.onnx"),
        help="Age/gender ONNX model path.",
    )
    parser.add_argument(
        "--age-labels",
        default=DEFAULT_AGE_LABELS,
        help="Age labels CSV or path to a label file.",
    )
    parser.add_argument(
        "--gender-labels",
        default=DEFAULT_GENDER_LABELS,
        help="Gender labels CSV or path to a label file.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "tools/output/face_age_gender_onnx"),
        help="Directory for annotated results.",
    )
    parser.add_argument(
        "--face-threshold",
        type=float,
        default=0.7,
        help="Face confidence threshold.",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.3,
        help="NMS IoU threshold for UltraFace.",
    )
    parser.add_argument(
        "--candidate-size",
        type=int,
        default=200,
        help="Number of top face boxes kept before NMS.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=-1,
        help="Keep top-k face boxes after NMS. Use -1 for all.",
    )
    parser.add_argument(
        "--face-expand-ratio",
        type=float,
        default=0.30,
        help="Extra crop margin on each side before age/gender inference.",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Preferred inference device.",
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        default=None,
        help="Explicit onnxruntime providers. Overrides --device.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan directories for images.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Limit number of processed images. Use 0 for no limit.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display annotated images.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save annotated images.",
    )
    return parser.parse_args()


def resolve_providers(device: str, explicit: Sequence[str] | None) -> List[str]:
    if explicit:
        return list(explicit)

    providers = ["CPUExecutionProvider"]
    if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return providers


def make_session(model_path: Path, providers: Sequence[str]) -> ort.InferenceSession:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(str(model_path), sess_options=options, providers=list(providers))


def collect_image_paths(path_text: str, recursive: bool, max_images: int) -> List[Path]:
    path = Path(path_text)
    if not path.exists():
        raise FileNotFoundError(f"Input path not found: {path}")
    if path.is_file():
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image suffix: {path.suffix}")
        return [path]

    iterator: Iterable[Path] = path.rglob("*") if recursive else path.iterdir()
    image_paths = sorted(
        item for item in iterator if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
    )
    if max_images > 0:
        image_paths = image_paths[:max_images]
    return image_paths


def parse_labels(text: str, expected_count: int, prefix: str) -> List[str]:
    candidate_path = Path(text)
    if candidate_path.is_file():
        labels = [
            line.strip()
            for line in candidate_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        labels = [item.strip() for item in text.split(",") if item.strip()]

    if len(labels) != expected_count:
        raise ValueError(
            f"{prefix} labels count {len(labels)} does not match expected {expected_count}"
        )
    return labels


def ensure_uint8_image(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image

    if image.size == 0:
        return image.astype(np.uint8)

    image_f32 = image.astype(np.float32)
    min_value = float(np.min(image_f32))
    max_value = float(np.max(image_f32))
    if max_value - min_value < 1e-6:
        return np.zeros_like(image_f32, dtype=np.uint8)

    normalized = (image_f32 - min_value) * (255.0 / (max_value - min_value))
    return normalized.clip(0.0, 255.0).astype(np.uint8)


def normalize_bgr_image(image: np.ndarray) -> np.ndarray:
    image = ensure_uint8_image(image)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError(f"Unsupported image shape: {image.shape}")


def expand_rect(x: int, y: int, w: int, h: int, image_w: int, image_h: int, ratio: float) -> tuple[int, int, int, int]:
    if ratio <= 0.0:
        return x, y, w, h

    pad_w = int(round(w * ratio))
    pad_h = int(round(h * ratio))
    x0 = max(0, x - pad_w)
    y0 = max(0, y - pad_h)
    x1 = min(image_w, x + w + pad_w)
    y1 = min(image_h, y + h + pad_h)
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float32).reshape(-1)
    shifted = logits - np.max(logits)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values)


def generate_priors(input_w: int, input_h: int) -> np.ndarray:
    priors = []
    for scale_idx, stride in enumerate(ULTRAFACE_STRIDES):
        fm_w = int(np.ceil(float(input_w) / float(stride)))
        fm_h = int(np.ceil(float(input_h) / float(stride)))
        scale_w = float(input_w) / float(stride)
        scale_h = float(input_h) / float(stride)

        for y in range(fm_h):
            for x in range(fm_w):
                x_center = np.clip((x + 0.5) / scale_w, 0.0, 1.0)
                y_center = np.clip((y + 0.5) / scale_h, 0.0, 1.0)
                for min_box in ULTRAFACE_MIN_BOXES[scale_idx]:
                    priors.append(
                        [
                            x_center,
                            y_center,
                            np.clip(float(min_box) / float(input_w), 0.0, 1.0),
                            np.clip(float(min_box) / float(input_h), 0.0, 1.0),
                        ]
                    )
    return np.asarray(priors, dtype=np.float32)


def squeeze_dims(dims: Sequence[int]) -> List[int]:
    squeezed = list(dims)
    while len(squeezed) > 2 and squeezed and squeezed[0] == 1:
        squeezed.pop(0)
    while len(squeezed) > 2 and squeezed and squeezed[-1] == 1:
        squeezed.pop()
    return squeezed


def normalize_output_layout(array: np.ndarray, num_priors: int, channel_dim: int) -> np.ndarray | None:
    dims = squeeze_dims(array.shape)
    total = num_priors * channel_dim
    flat = array.reshape(-1)

    if len(dims) == 1 and dims[0] == total:
        return flat.reshape(num_priors, channel_dim)
    if len(dims) == 2 and dims[0] == num_priors and dims[1] == channel_dim:
        return array.reshape(num_priors, channel_dim)
    if len(dims) == 2 and dims[0] == channel_dim and dims[1] == num_priors:
        return array.reshape(channel_dim, num_priors).transpose(1, 0)
    return None


def decode_boxes(raw_boxes: np.ndarray, priors: np.ndarray) -> np.ndarray:
    dx = raw_boxes[:, 0]
    dy = raw_boxes[:, 1]
    dw = raw_boxes[:, 2]
    dh = raw_boxes[:, 3]

    cx = dx * ULTRAFACE_CENTER_VARIANCE * priors[:, 2] + priors[:, 0]
    cy = dy * ULTRAFACE_CENTER_VARIANCE * priors[:, 3] + priors[:, 1]
    width = np.exp(dw * ULTRAFACE_SIZE_VARIANCE) * priors[:, 2]
    height = np.exp(dh * ULTRAFACE_SIZE_VARIANCE) * priors[:, 3]

    x1 = np.clip(cx - 0.5 * width, 0.0, 1.0)
    y1 = np.clip(cy - 0.5 * height, 0.0, 1.0)
    x2 = np.clip(cx + 0.5 * width, 0.0, 1.0)
    y2 = np.clip(cy + 0.5 * height, 0.0, 1.0)
    return np.stack((x1, y1, x2, y2), axis=1)


def compute_iou(box: np.ndarray, other_boxes: np.ndarray) -> np.ndarray:
    xx1 = np.maximum(box[0], other_boxes[:, 0])
    yy1 = np.maximum(box[1], other_boxes[:, 1])
    xx2 = np.minimum(box[2], other_boxes[:, 2])
    yy2 = np.minimum(box[3], other_boxes[:, 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)
    inter = inter_w * inter_h

    area_box = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    area_other = np.maximum(0.0, other_boxes[:, 2] - other_boxes[:, 0]) * np.maximum(
        0.0, other_boxes[:, 3] - other_boxes[:, 1]
    )
    denom = area_box + area_other - inter

    iou = np.zeros_like(inter)
    valid = denom > 1e-6
    iou[valid] = inter[valid] / denom[valid]
    return iou


def to_image_detection(box: np.ndarray, image_w: int, image_h: int, score: float, label_id: int) -> FaceDetection:
    x1 = int(np.floor(box[0] * image_w))
    y1 = int(np.floor(box[1] * image_h))
    x2 = int(np.ceil(box[2] * image_w))
    y2 = int(np.ceil(box[3] * image_h))

    x1 = int(np.clip(x1, 0, max(0, image_w - 1)))
    y1 = int(np.clip(y1, 0, max(0, image_h - 1)))
    x2 = int(np.clip(x2, 0, max(0, image_w - 1)))
    y2 = int(np.clip(y2, 0, max(0, image_h - 1)))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    return FaceDetection(
        x=x1,
        y=y1,
        w=max(1, x2 - x1),
        h=max(1, y2 - y1),
        score=float(score),
        label_id=label_id,
    )


class UltraFaceOnnx:
    def __init__(self, model_path: Path, providers: Sequence[str]) -> None:
        self.session = make_session(model_path, providers)
        self.input_name = self.session.get_inputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        self.input_h, self.input_w, self.use_nhwc = self._get_input_layout(input_shape)
        self.priors = generate_priors(self.input_w, self.input_h)

    @staticmethod
    def _get_input_layout(input_shape: Sequence[int | str | None]) -> tuple[int, int, bool]:
        input_h = 240
        input_w = 320
        use_nhwc = False
        if len(input_shape) != 4:
            return input_h, input_w, use_nhwc

        if input_shape[1] == 3:
            if isinstance(input_shape[2], int) and input_shape[2] > 0:
                input_h = int(input_shape[2])
            if isinstance(input_shape[3], int) and input_shape[3] > 0:
                input_w = int(input_shape[3])
            return input_h, input_w, False

        if input_shape[3] == 3:
            if isinstance(input_shape[1], int) and input_shape[1] > 0:
                input_h = int(input_shape[1])
            if isinstance(input_shape[2], int) and input_shape[2] > 0:
                input_w = int(input_shape[2])
            return input_h, input_w, True

        return input_h, input_w, use_nhwc

    def _preprocess(self, image_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(image_bgr, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb = (rgb - ULTRAFACE_IMAGE_MEAN) / ULTRAFACE_IMAGE_STD
        if self.use_nhwc:
            return np.expand_dims(rgb, axis=0)
        return np.expand_dims(np.transpose(rgb, (2, 0, 1)), axis=0)

    def _split_outputs(self, outputs: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        scores = None
        boxes = None
        num_priors = self.priors.shape[0]

        for meta, output in zip(self.session.get_outputs(), outputs):
            name = meta.name.lower()
            if scores is None and ("score" in name or "conf" in name):
                scores = normalize_output_layout(output, num_priors, 2)
                continue
            if boxes is None and ("box" in name or "loc" in name):
                boxes = normalize_output_layout(output, num_priors, 4)
                continue

        if scores is None or boxes is None:
            for output in outputs:
                if scores is None:
                    scores = normalize_output_layout(output, num_priors, 2)
                    if scores is not None:
                        continue
                if boxes is None:
                    boxes = normalize_output_layout(output, num_priors, 4)

        if scores is None or boxes is None:
            raise RuntimeError("Failed to identify UltraFace outputs.")
        return scores.astype(np.float32), boxes.astype(np.float32)

    def predict(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float,
        iou_threshold: float,
        candidate_size: int,
        top_k: int,
    ) -> List[FaceDetection]:
        input_tensor = self._preprocess(image_bgr)
        outputs = self.session.run(None, {self.input_name: input_tensor})
        scores, raw_boxes = self._split_outputs(outputs)
        decoded_boxes = decode_boxes(raw_boxes, self.priors)

        detections: List[FaceDetection] = []
        for class_index in range(1, scores.shape[1]):
            class_scores = scores[:, class_index]
            keep_mask = class_scores > conf_threshold
            if not np.any(keep_mask):
                continue

            candidate_boxes = decoded_boxes[keep_mask]
            candidate_scores = class_scores[keep_mask]
            order = np.argsort(-candidate_scores)
            if candidate_size > 0:
                order = order[:candidate_size]
            candidate_boxes = candidate_boxes[order]
            candidate_scores = candidate_scores[order]

            picked: List[int] = []
            for idx in range(candidate_boxes.shape[0]):
                if not picked:
                    picked.append(idx)
                else:
                    ious = compute_iou(candidate_boxes[idx], candidate_boxes[np.asarray(picked)])
                    if np.any(ious > iou_threshold):
                        continue
                    picked.append(idx)
                if top_k > 0 and len(picked) >= top_k:
                    break

            for idx in picked:
                detections.append(
                    to_image_detection(
                        candidate_boxes[idx],
                        image_bgr.shape[1],
                        image_bgr.shape[0],
                        candidate_scores[idx],
                        class_index,
                    )
                )

        detections.sort(key=lambda item: item.score, reverse=True)
        return detections


class AgeGenderOnnx:
    def __init__(self, model_path: Path, age_labels: Sequence[str], gender_labels: Sequence[str], providers: Sequence[str]) -> None:
        self.session = make_session(model_path, providers)
        self.input_name = self.session.get_inputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        self.input_h, self.input_w = self._get_input_size(input_shape)
        self.age_labels = list(age_labels)
        self.gender_labels = list(gender_labels)
        self.age_output_index, self.gender_output_index = self._resolve_output_indices()

    @staticmethod
    def _get_input_size(input_shape: Sequence[int | str | None]) -> tuple[int, int]:
        input_h = 128
        input_w = 96
        if len(input_shape) == 4 and input_shape[1] == 1:
            if isinstance(input_shape[2], int) and input_shape[2] > 0:
                input_h = int(input_shape[2])
            if isinstance(input_shape[3], int) and input_shape[3] > 0:
                input_w = int(input_shape[3])
        return input_h, input_w

    def _resolve_output_indices(self) -> tuple[int, int]:
        outputs = self.session.get_outputs()
        age_index = next((idx for idx, meta in enumerate(outputs) if "age" in meta.name.lower()), None)
        gender_index = next((idx for idx, meta in enumerate(outputs) if "gender" in meta.name.lower()), None)

        if age_index is None or gender_index is None:
            for idx, meta in enumerate(outputs):
                shape = meta.shape
                if not shape:
                    continue
                last_dim = shape[-1]
                if isinstance(last_dim, int) and last_dim == len(self.age_labels) and age_index is None:
                    age_index = idx
                elif isinstance(last_dim, int) and last_dim == len(self.gender_labels) and gender_index is None:
                    gender_index = idx

        if age_index is None or gender_index is None:
            if len(outputs) != 2:
                raise RuntimeError("Failed to identify age/gender output heads.")
            age_index, gender_index = 0, 1

        return age_index, gender_index

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        resized = cv2.resize(gray, (self.input_w, self.input_h), interpolation=cv2.INTER_AREA)
        resized = resized.astype(np.float32) / 255.0
        resized = (resized - AGE_GENDER_MEAN) / AGE_GENDER_STD
        return resized[np.newaxis, np.newaxis, :, :]

    def predict(self, image: np.ndarray) -> AgeGenderPrediction:
        input_tensor = self._preprocess(image)
        outputs = self.session.run(None, {self.input_name: input_tensor})

        age_logits = np.asarray(outputs[self.age_output_index], dtype=np.float32).reshape(-1)
        gender_logits = np.asarray(outputs[self.gender_output_index], dtype=np.float32).reshape(-1)
        age_probs = softmax(age_logits)
        gender_probs = softmax(gender_logits)

        age_index = int(np.argmax(age_probs))
        gender_index = int(np.argmax(gender_probs))
        return AgeGenderPrediction(
            age_index=age_index,
            age_label=self.age_labels[age_index],
            age_prob=float(age_probs[age_index]),
            gender_index=gender_index,
            gender_label=self.gender_labels[gender_index],
            gender_prob=float(gender_probs[gender_index]),
        )


def draw_label(image: np.ndarray, x: int, y: int, lines: Sequence[str]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    padding = 4
    line_height = 18
    width = 0
    for line in lines:
        text_size, _ = cv2.getTextSize(line, font, scale, thickness)
        width = max(width, text_size[0])

    box_x0 = max(0, x)
    box_y1 = max(line_height * len(lines) + padding * 2, y)
    box_y0 = max(0, box_y1 - (line_height * len(lines) + padding * 2))
    box_x1 = min(image.shape[1], box_x0 + width + padding * 2)

    cv2.rectangle(image, (box_x0, box_y0), (box_x1, box_y1), (0, 0, 0), -1)
    text_y = box_y0 + padding + 12
    for line in lines:
        cv2.putText(
            image,
            line,
            (box_x0 + padding, text_y),
            font,
            scale,
            (0, 255, 0),
            thickness,
            cv2.LINE_AA,
        )
        text_y += line_height


def annotate_image(
    image_bgr: np.ndarray,
    detections: Sequence[FaceDetection],
    predictions: Sequence[AgeGenderPrediction],
) -> np.ndarray:
    annotated = image_bgr.copy()
    for index, (det, pred) in enumerate(zip(detections, predictions)):
        x0, y0 = det.x, det.y
        x1, y1 = det.x + det.w, det.y + det.h
        cv2.rectangle(annotated, (x0, y0), (x1, y1), (0, 255, 0), 2)
        draw_label(
            annotated,
            x0,
            y0,
            [
                f"face#{index} {det.score:.2f}",
                f"age={pred.age_label} {pred.age_prob:.2f}",
                f"gender={pred.gender_label} {pred.gender_prob:.2f}",
            ],
        )
    return annotated


def main() -> None:
    args = parse_args()
    providers = resolve_providers(args.device, args.providers)
    image_paths = collect_image_paths(args.input, args.recursive, args.max_images)
    if not image_paths:
        raise SystemExit("No input images found.")

    age_labels = parse_labels(args.age_labels, expected_count=3, prefix="age")
    gender_labels = parse_labels(args.gender_labels, expected_count=2, prefix="gender")

    face_model_path = Path(args.face_model)
    age_gender_model_path = Path(args.age_gender_model)
    face_model = UltraFaceOnnx(face_model_path, providers)
    age_gender_model = AgeGenderOnnx(age_gender_model_path, age_labels, gender_labels, providers)

    output_dir = Path(args.output_dir)
    if not args.no_save:
        output_dir.mkdir(parents=True, exist_ok=True)

    print(f"face model: {face_model_path}")
    print(f"age/gender model: {age_gender_model_path}")
    print(f"providers: {providers}")
    print(f"images: {len(image_paths)}")

    for image_path in image_paths:
        raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            print(f"skip unreadable image: {image_path}")
            continue

        image_bgr = normalize_bgr_image(raw)
        detections = face_model.predict(
            image_bgr=image_bgr,
            conf_threshold=args.face_threshold,
            iou_threshold=args.iou_threshold,
            candidate_size=args.candidate_size,
            top_k=args.top_k,
        )

        predictions: List[AgeGenderPrediction] = []
        for det in detections:
            crop_x, crop_y, crop_w, crop_h = expand_rect(
                det.x,
                det.y,
                det.w,
                det.h,
                image_bgr.shape[1],
                image_bgr.shape[0],
                args.face_expand_ratio,
            )
            crop = image_bgr[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]
            predictions.append(age_gender_model.predict(crop))

        print(f"{image_path.name}: faces={len(detections)}")
        for index, (det, pred) in enumerate(zip(detections, predictions)):
            print(
                "  "
                f"#{index} bbox=({det.x},{det.y},{det.w},{det.h}) "
                f"face={det.score:.4f} age={pred.age_label}({pred.age_prob:.4f}) "
                f"gender={pred.gender_label}({pred.gender_prob:.4f})"
            )

        annotated = annotate_image(image_bgr, detections, predictions)
        if not args.no_save:
            output_path = output_dir / image_path.name
            cv2.imwrite(str(output_path), annotated)

        if args.show:
            cv2.imshow("face_age_gender_onnx", annotated)
            key = cv2.waitKey(0) & 0xFF
            if key in (27, ord("q")):
                break

    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
'''

/home/xdu/anaconda3/envs/mmdeploy/bin/python tools/face_age_gender_onnx.py \
  --input /home/xdu/智能座舱项目/单目深度估计/Lite-Mono/extracted_batch/5分位/ir_proc \
  --age-gender-model /home/xdu/智能座舱项目/DMS_OMS/dms-v1/models/mobilenetv3/age-cls/best_mobilenetv3_small_age_genderv2.onnx
  --show 

'''