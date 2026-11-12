import argparse
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
try:
    import onnxruntime as ort
except ImportError:
    ort = None
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DETECTOR_ROOT = REPO_ROOT / "Face-Detector-1MB-master"

if str(DETECTOR_ROOT) not in sys.path:
    sys.path.insert(0, str(DETECTOR_ROOT))

import vision.utils.box_utils_numpy as box_utils  # noqa: E402
from age_gender_common import (  # noqa: E402
    DEFAULT_MEAN,
    DEFAULT_RGB_MEAN,
    DEFAULT_RGB_STD,
    DEFAULT_STD,
    collect_image_paths,
    infer_input_channels_from_state_dict,
    parse_label_names,
    preprocess_pil_image,
    resolve_preprocess_mode,
    sanitize_state_dict,
)


IMAGE_MEAN = np.array([127.0, 127.0, 127.0], dtype=np.float32)
IMAGE_STD = 128.0
CENTER_VARIANCE = 0.1
SIZE_VARIANCE = 0.2
MIN_BOXES = [[10, 16, 24], [32, 48], [64, 96], [128, 192, 256]]
STRIDES = [8, 16, 32, 64]
DEFAULT_DET_MODEL = DETECTOR_ROOT / "models/onnx/version-slim-320_simplified.onnx"


class MobileNetV3GenderClassifier(nn.Module):
    def __init__(self, gender_num_classes, input_channels=3, pretrained=False):
        super().__init__()
        # backbone = timm.create_model("mobilenetv3_small_100", pretrained=pretrained)
        backbone = timm.create_model("mobilenetv3_large_100", pretrained=pretrained)

        if input_channels == 1:
            old_conv = backbone.conv_stem
            backbone.conv_stem = nn.Conv2d(
                1,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
            backbone.conv_stem.weight.data = old_conv.weight.data.mean(dim=1, keepdim=True)
        elif input_channels != 3:
            raise ValueError(f"Unsupported input_channels: {input_channels}")

        in_features = backbone.classifier.in_features
        backbone.classifier = nn.Identity()

        self.backbone = backbone
        self.gender_head = nn.Linear(in_features, gender_num_classes)
        self.input_channels = input_channels
        self.preprocess_mode = "gray1" if input_channels == 1 else "rgb"

    def forward(self, x):
        features = self.backbone(x)
        return self.gender_head(features)


def parse_args():
    parser = argparse.ArgumentParser(description="Infer gender with a PyTorch checkpoint.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Single image path")
    group.add_argument("--image-dir", type=str, help="Directory of images")
    parser.add_argument("--model-path", type=str, required=True, help="Checkpoint .pth path")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save results")
    parser.add_argument("--img_h", type=int, default=128)
    parser.add_argument("--img_w", type=int, default=96)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gender-num-classes", type=int, default=None)
    parser.add_argument("--gender-names", type=str, default=None, help="Comma-separated names or a text file")
    parser.add_argument(
        "--input-mode",
        type=str,
        default="auto",
        choices=["auto", "gray1", "gray3", "rgb"],
        help="Override preprocessing mode. auto uses checkpoint metadata when available.",
    )
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for gender classification")

    parser.add_argument(
        "--detect-face",
        action="store_true",
        help="Run UltraFace detection before gender classification.",
    )
    parser.add_argument("--det-model-path", type=str, default=str(DEFAULT_DET_MODEL))
    parser.add_argument(
        "--det-input-size",
        type=str,
        default="320,240",
        help="Detector input size in 'width,height' format",
    )
    parser.add_argument(
        "--det-model-kind",
        type=str,
        default="auto",
        choices=["auto", "simplified", "direct"],
        help="UltraFace simplified models need local box decode; direct models do not.",
    )
    parser.add_argument("--det-threshold", type=float, default=0.7)
    parser.add_argument("--det-iou-threshold", type=float, default=0.3)
    parser.add_argument("--det-candidate-size", type=int, default=200)
    parser.add_argument("--det-top-k", type=int, default=-1)
    parser.add_argument("--face-margin", type=float, default=0.15)
    parser.add_argument("--min-face-size", type=int, default=20)
    parser.add_argument("--font-path", type=str, default=None, help="Optional .ttf/.ttc font for labels")
    parser.add_argument("--font-size", type=int, default=16)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def build_gender_model_from_checkpoint(checkpoint_path, device, gender_num_classes=None):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    state_dict = sanitize_state_dict(state_dict)

    gender_key = "gender_head.weight"
    if gender_key not in state_dict:
        raise KeyError("Could not infer gender classes from checkpoint state dict")
    if gender_num_classes is None:
        gender_num_classes = int(state_dict[gender_key].shape[0])

    input_channels = infer_input_channels_from_state_dict(state_dict)
    preprocess_mode = resolve_preprocess_mode(
        "auto",
        input_channels,
        checkpoint.get("input_mode") if isinstance(checkpoint, dict) else None,
    )

    model = MobileNetV3GenderClassifier(
        gender_num_classes,
        input_channels=input_channels,
        pretrained=False,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    model.preprocess_mode = preprocess_mode
    return model, gender_num_classes


def format_prediction(gender_name, gender_conf):
    return f"gender={gender_name} {gender_conf:.2f}"


def sanitize_path_component(value):
    safe_value = str(value).strip().replace("/", "_").replace("\\", "_").replace(" ", "_")
    return safe_value or "unknown"


def make_class_dir_name(gender_id, gender_name):
    safe_name = sanitize_path_component(gender_name)
    return f"{gender_id}_{safe_name}"


def get_relative_parent(image_path, image_dir=None):
    if image_dir is None:
        return Path()
    try:
        return image_path.relative_to(image_dir).parent
    except ValueError:
        return Path()


def ensure_unique_path(path):
    if not path.exists() and not path.is_symlink():
        return path

    for index in range(1, 1000000):
        candidate = path.with_name(f"{path.stem}_{index:02d}{path.suffix}")
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
    raise RuntimeError(f"Failed to create a unique output path for {path}")


def build_save_path(output_dir, class_dir_name, image_path, gender_name, gender_conf, image_dir=None, face_idx=None):
    relative_parent = get_relative_parent(image_path, image_dir)
    safe_name = sanitize_path_component(gender_name)
    suffix = image_path.suffix if image_path.suffix else ".jpg"
    parts = [safe_name, f"{gender_conf:.4f}"]
    if face_idx is not None:
        parts.append(f"face{face_idx:02d}")
    file_name = "_".join(parts) + suffix
    path = output_dir / class_dir_name / relative_parent / file_name
    return ensure_unique_path(path)


def create_image_symlink(image_path, save_path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    target = os.path.relpath(image_path.resolve(), start=save_path.parent.resolve())
    save_path.symlink_to(target)


def resolve_providers(device):
    if ort is None:
        raise ImportError("onnxruntime is required when --detect-face is enabled")
    providers = ["CPUExecutionProvider"]
    if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return providers


def parse_input_size(text):
    width, height = [int(v.strip()) for v in text.split(",")]
    return width, height


def generate_priors(image_size, min_boxes=MIN_BOXES, strides=STRIDES):
    width, height = image_size
    feature_map_w_h_list = []
    for size in (width, height):
        feature_map_w_h_list.append([math.ceil(size / stride) for stride in strides])

    priors = []
    for index, stride in enumerate(strides):
        scale_w = width / stride
        scale_h = height / stride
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


def preprocess_detector(image_bgr, input_size):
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
        raise RuntimeError("Failed to identify detector outputs.")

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


def predict_faces(
    image_width,
    image_height,
    confidences,
    boxes,
    prob_threshold,
    iou_threshold,
    top_k,
    candidate_size,
):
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
        return (
            np.empty((0, 4), dtype=np.int32),
            np.asarray([], dtype=np.int32),
            np.asarray([], dtype=np.float32),
        )

    picked_box_probs = np.concatenate(picked_box_probs)
    picked_box_probs[:, 0] *= image_width
    picked_box_probs[:, 1] *= image_height
    picked_box_probs[:, 2] *= image_width
    picked_box_probs[:, 3] *= image_height

    boxes = np.rint(picked_box_probs[:, :4]).astype(np.int32)
    boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, image_width - 1)
    boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, image_height - 1)
    return boxes, np.asarray(picked_labels, dtype=np.int32), picked_box_probs[:, 4]


def infer_detector_kind(kind_arg, model_path, raw_boxes):
    if kind_arg != "auto":
        return kind_arg

    model_name = Path(model_path).name.lower()
    if "simplified" in model_name or "without_postprocessing" in model_name:
        return "simplified"

    min_value = float(raw_boxes.min())
    max_value = float(raw_boxes.max())
    if min_value < -1.0 or max_value > 2.0:
        return "simplified"
    return "direct"


def expand_box(box, image_width, image_height, margin):
    x1, y1, x2, y2 = [int(v) for v in box]
    face_w = max(1, x2 - x1)
    face_h = max(1, y2 - y1)
    pad_w = int(round(face_w * margin))
    pad_h = int(round(face_h * margin))
    x1 = max(0, x1 - pad_w)
    y1 = max(0, y1 - pad_h)
    x2 = min(image_width - 1, x2 + pad_w)
    y2 = min(image_height - 1, y2 + pad_h)
    return np.array([x1, y1, x2, y2], dtype=np.int32)


def crop_face(image_bgr, box, margin):
    image_height, image_width = image_bgr.shape[:2]
    x1, y1, x2, y2 = expand_box(box, image_width, image_height, margin)
    if x2 <= x1 or y2 <= y1:
        return None, (x1, y1, x2, y2)
    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None, (x1, y1, x2, y2)
    return crop, (x1, y1, x2, y2)


def preprocess_face_crop(face_bgr, img_h, img_w, input_mode):
    if input_mode == "gray1":
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (img_w, img_h))
        tensor = gray.astype(np.float32) / 255.0
        tensor = (tensor - DEFAULT_MEAN) / DEFAULT_STD
        return tensor[np.newaxis, np.newaxis, :, :].astype(np.float32)

    if input_mode == "gray3":
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (img_w, img_h)).astype(np.float32) / 255.0
        gray = (gray - DEFAULT_MEAN) / DEFAULT_STD
        tensor = np.stack([gray, gray, gray], axis=0)
        return tensor[np.newaxis, :, :, :].astype(np.float32)

    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (img_w, img_h)).astype(np.float32) / 255.0
    rgb = np.transpose(rgb, (2, 0, 1))
    mean = np.asarray(DEFAULT_RGB_MEAN, dtype=np.float32)[:, np.newaxis, np.newaxis]
    std = np.asarray(DEFAULT_RGB_STD, dtype=np.float32)[:, np.newaxis, np.newaxis]
    tensor = (rgb - mean) / std
    return tensor[np.newaxis, :, :, :].astype(np.float32)


def load_font(font_path, font_size):
    if font_path:
        return ImageFont.truetype(font_path, font_size)
    try:
        return ImageFont.truetype("arial.ttf", font_size)
    except Exception:
        return ImageFont.load_default()


def make_session(model_path, providers):
    if ort is None:
        raise ImportError("onnxruntime is required when --detect-face is enabled")
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(model_path, sess_options=options, providers=providers)


def draw_annotations(image_bgr, results, font):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(image)

    for result in results:
        x1, y1, x2, y2 = result["box"]
        text = result["label"]

        draw.rectangle((x1, y1, x2, y2), outline=(0, 255, 0), width=2)

        if hasattr(draw, "textbbox"):
            bbox = draw.textbbox((0, 0), text, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
        else:
            text_w, text_h = draw.textsize(text, font=font)
        text_x = x1
        text_y = max(0, y1 - text_h - 6)
        draw.rectangle((text_x, text_y, text_x + text_w + 8, text_y + text_h + 6), fill=(0, 128, 0))
        draw.text((text_x + 4, text_y + 3), text, fill=(255, 255, 255), font=font)

    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def classify_faces_batch(model, face_bgr_list, img_h, img_w, input_mode, device):
    if not face_bgr_list:
        return []

    batch = np.concatenate(
        [preprocess_face_crop(face_bgr, img_h, img_w, input_mode) for face_bgr in face_bgr_list],
        axis=0,
    )
    input_tensor = torch.from_numpy(batch).to(device)
    gender_logits = model(input_tensor)
    gender_probs = torch.softmax(gender_logits, dim=1)
    gender_ids = gender_probs.argmax(dim=1)
    gender_confs = gender_probs.gather(1, gender_ids.unsqueeze(1)).squeeze(1)

    return [
        {
            "gender_id": int(gender_id.item()),
            "gender_conf": float(gender_conf.item()),
        }
        for gender_id, gender_conf in zip(gender_ids, gender_confs)
    ]


def iter_batches(items, batch_size):
    batch_size = max(1, int(batch_size))
    for start in range(0, len(items), batch_size):
        yield start, items[start:start + batch_size]


def run_whole_image_mode(args, model, preprocess_mode, gender_names, image_paths):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir_root = Path(args.image_dir) if args.image_dir is not None else None

    print(f"loaded model: {args.model_path}")
    print(f"preprocess mode: {preprocess_mode}")
    print(f"images to infer: {len(image_paths)}")
    print(f"batch size: {args.batch_size}")

    total_cls_ms = 0.0
    processed_images = 0
    device = next(model.parameters()).device
    with torch.no_grad():
        for batch_start, batch_paths in iter_batches(image_paths, args.batch_size):
            batch_items = []
            for batch_offset, image_path in enumerate(batch_paths, start=batch_start + 1):
                try:
                    tensor = preprocess_pil_image(
                        image_path,
                        args.img_h,
                        args.img_w,
                        input_mode=preprocess_mode,
                    )
                except Exception as exc:
                    print(f"[{batch_offset}/{len(image_paths)}] skip unreadable image: {image_path} | {exc}")
                    continue
                batch_items.append((batch_offset, image_path, tensor))

            if not batch_items:
                continue

            batch_tensor = torch.cat([item[2] for item in batch_items], dim=0).to(device)
            cls_start = time.perf_counter()
            gender_logits = model(batch_tensor)
            gender_probs = torch.softmax(gender_logits, dim=1)
            cls_elapsed_ms = (time.perf_counter() - cls_start) * 1000.0
            total_cls_ms += cls_elapsed_ms
            processed_images += len(batch_items)

            gender_ids = gender_probs.argmax(dim=1)
            gender_confs = gender_probs.gather(1, gender_ids.unsqueeze(1)).squeeze(1)

            for item, gender_id_tensor, gender_conf_tensor in zip(batch_items, gender_ids, gender_confs):
                display_idx, image_path, _ = item
                gender_id = int(gender_id_tensor.item())
                gender_conf = float(gender_conf_tensor.item())
                gender_name = gender_names[gender_id]

                text_label = format_prediction(gender_name, gender_conf)
                class_dir_name = make_class_dir_name(gender_id, gender_name)
                save_path = build_save_path(
                    output_dir,
                    class_dir_name,
                    image_path,
                    gender_name,
                    gender_conf,
                    image_dir_root,
                )
                create_image_symlink(image_path, save_path)
                print(f"[{display_idx}/{len(image_paths)}] {image_path.name} -> {save_path} | {text_label}")

    if processed_images:
        avg_cls_ms = total_cls_ms / processed_images
        print(f"summary: images={processed_images}, avg_cls={avg_cls_ms:.2f} ms/image")


def run_face_detector_mode(args, model, preprocess_mode, gender_names, image_paths):
    providers = resolve_providers(args.device)
    det_input_size = parse_input_size(args.det_input_size)
    det_priors = generate_priors(det_input_size)
    detector_session = make_session(args.det_model_path, providers)
    detector_input_name = detector_session.get_inputs()[0].name
    font = load_font(args.font_path, args.font_size) if args.show else None

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir_root = Path(args.image_dir) if args.image_dir is not None else None

    print(f"loaded model: {args.model_path}")
    print(f"preprocess mode: {preprocess_mode}")
    print(f"detector: {args.det_model_path}")
    print(f"providers: {providers}")
    print(f"images to infer: {len(image_paths)}")
    print(f"batch size: {args.batch_size}")

    total_det_ms = 0.0
    total_cls_ms = 0.0
    total_faces = 0
    processed_images = 0
    device = next(model.parameters()).device

    with torch.no_grad():
        for idx, image_path in enumerate(image_paths, start=1):
            image_bgr = cv2.imread(str(image_path))
            if image_bgr is None:
                print(f"[{idx}/{len(image_paths)}] skip unreadable image: {image_path}")
                continue
            processed_images += 1

            det_input = preprocess_detector(image_bgr, det_input_size)
            det_start = time.perf_counter()
            det_outputs = detector_session.run(None, {detector_input_name: det_input})
            det_elapsed_ms = (time.perf_counter() - det_start) * 1000.0
            total_det_ms += det_elapsed_ms

            scores, raw_boxes = split_outputs(detector_session, det_outputs)
            det_kind = infer_detector_kind(args.det_model_kind, args.det_model_path, raw_boxes)
            decoded_boxes = decode_boxes(raw_boxes, det_priors) if det_kind == "simplified" else raw_boxes

            boxes, _, probs = predict_faces(
                image_bgr.shape[1],
                image_bgr.shape[0],
                scores,
                decoded_boxes,
                args.det_threshold,
                args.det_iou_threshold,
                args.det_top_k,
                args.det_candidate_size,
            )

            face_items = []
            for face_idx, (box, face_conf) in enumerate(zip(boxes, probs), start=1):
                x1, y1, x2, y2 = [int(v) for v in box]
                if min(x2 - x1, y2 - y1) < args.min_face_size:
                    continue

                face_crop, expanded_box = crop_face(image_bgr, box, args.face_margin)
                if face_crop is None:
                    continue

                face_items.append(
                    {
                        "face_idx": face_idx,
                        "face_conf": float(face_conf),
                        "expanded_box": expanded_box,
                        "face_crop": face_crop,
                    }
                )

            results = []
            cls_time_for_image = 0.0
            for _, face_batch in iter_batches(face_items, args.batch_size):
                cls_start = time.perf_counter()
                cls_results = classify_faces_batch(
                    model,
                    [item["face_crop"] for item in face_batch],
                    args.img_h,
                    args.img_w,
                    preprocess_mode,
                    device,
                )
                cls_elapsed_ms = (time.perf_counter() - cls_start) * 1000.0
                cls_time_for_image += cls_elapsed_ms

                for item, cls_result in zip(face_batch, cls_results):
                    gender_name = gender_names[cls_result["gender_id"]]
                    class_dir_name = make_class_dir_name(cls_result["gender_id"], gender_name)
                    label = f"{gender_name} {cls_result['gender_conf']:.2f}"
                    results.append(
                        {
                            "box": tuple(int(v) for v in item["expanded_box"]),
                            "label": label,
                        }
                    )

                    save_path = build_save_path(
                        output_dir,
                        class_dir_name,
                        image_path,
                        gender_name,
                        cls_result["gender_conf"],
                        image_dir_root,
                        face_idx=item["face_idx"],
                    )
                    create_image_symlink(image_path, save_path)

                    print(
                        f"[{idx}/{len(image_paths)}] {image_path.name} face#{item['face_idx']} "
                        f"{item['expanded_box'][0]},{item['expanded_box'][1]},{item['expanded_box'][2]},{item['expanded_box'][3]} "
                        f"| det={item['face_conf']:.2f} | {label} | link={save_path}"
                    )

            total_cls_ms += cls_time_for_image
            total_faces += len(results)

            print(
                f"[{idx}/{len(image_paths)}] {image_path.name} "
                f"| faces={len(results)} | det={det_elapsed_ms:.2f} ms | cls={cls_time_for_image:.2f} ms"
            )

            if args.show:
                annotated = draw_annotations(image_bgr, results, font)
                cv2.imshow("face_gender_pth", annotated)
                if cv2.waitKey(0) & 0xFF == ord("q"):
                    break

    if args.show:
        cv2.destroyAllWindows()

    if processed_images:
        avg_det_ms = total_det_ms / processed_images
        avg_cls_ms = total_cls_ms / processed_images
        print(
            f"summary: images={processed_images}, faces={total_faces}, "
            f"avg_det={avg_det_ms:.2f} ms/image, avg_cls={avg_cls_ms:.2f} ms/image"
        )


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, gender_num_classes = build_gender_model_from_checkpoint(
        args.model_path,
        device=device,
        gender_num_classes=args.gender_num_classes,
    )
    preprocess_mode = resolve_preprocess_mode(
        args.input_mode,
        getattr(model, "input_channels", 3),
        getattr(model, "preprocess_mode", None),
    )

    gender_names = parse_label_names(args.gender_names, gender_num_classes, "gender")
    image_paths = collect_image_paths(
        image=args.image,
        image_dir=args.image_dir,
        recursive=args.recursive,
        max_images=args.max_images,
    )

    if args.detect_face:
        run_face_detector_mode(args, model, preprocess_mode, gender_names, image_paths)
    else:
        run_whole_image_mode(args, model, preprocess_mode, gender_names, image_paths)


if __name__ == "__main__":
    main()
'''
/home/xdu/anaconda3/envs/simlingo/bin/python \
  /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/infer_gender_pth.py \
  --image-dir /home/xdu/智能座舱项目/DMS_OMS/dms-v1/debug_out-suv/age_gender \
  --model-path /home/xdu/智能座舱项目/Train/tools/best_mobilenetv3_large_100_0324_gender_split_dataset_gray_3source_0325.pth \
  --output-dir /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/output/debug_out-gray2 \
  --device cuda:1 \
  --gender-names female,male \
  --input-mode gray3 \
  --recursive

/home/xdu/anaconda3/envs/simlingo/bin/python \
  /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/infer_gender_pth.py \
  --image-dir /home/xdu/智能座舱项目/Train/dataset/age_gender/gender_confident_thr0.7_by_class/imdb_wiki_combined_clean_resplit_drop/train/0_female \
  --model-path /home/xdu/智能座舱项目/Train/tools/best_mobilenetv3_large_100_0324_gender_split_dataset_gray_3source_0325.pth \
  --output-dir /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/output/debug_out-gray4 \
  --device cuda:1 \
  --gender-names female,male \
  --input-mode gray3 \
  --batch-size 256 \
  --recursive

'''