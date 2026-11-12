import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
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
    annotate_and_save,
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


class MobileNetV3AgeClassifier(nn.Module):
    def __init__(self, age_num_classes, input_channels=3, pretrained=False, loss_type="ce"):
        super().__init__()
        backbone = timm.create_model("mobilenetv3_small_100", pretrained=pretrained)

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
        if loss_type == "ordinal":
            if age_num_classes < 2:
                raise ValueError("Ordinal regression requires at least 2 age classes.")
            self.age_head = CoralAgeHead(in_features, age_num_classes)
        else:
            self.age_head = nn.Linear(in_features, age_num_classes)
        self.input_channels = input_channels
        self.age_num_classes = age_num_classes
        self.loss_type = loss_type
        self.preprocess_mode = "gray1" if input_channels == 1 else "rgb"

    def forward(self, x):
        features = self.backbone(x)
        return self.age_head(features)


class CoralAgeHead(nn.Module):
    def __init__(self, in_features, age_num_classes):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, 1))
        self.bias = nn.Parameter(torch.zeros(age_num_classes - 1))
        nn.init.normal_(self.weight, mean=0.0, std=0.01)

    def forward(self, features):
        base = features @ self.weight
        return base + self.bias


def parse_args():
    parser = argparse.ArgumentParser(description="Infer age with a PyTorch checkpoint.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Single image path")
    group.add_argument("--image-dir", type=str, help="Directory of images")
    parser.add_argument("--model-path", type=str, required=True, help="Checkpoint .pth path")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save results")
    parser.add_argument("--img_h", type=int, default=128)
    parser.add_argument("--img_w", type=int, default=96)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--age-num-classes", type=int, default=None)
    parser.add_argument("--age-names", type=str, default=None, help="Comma-separated names or a text file")
    parser.add_argument(
        "--loss-type",
        type=str,
        default="auto",
        choices=["auto", "ce", "ordinal"],
        help="Override checkpoint age head type. auto prefers checkpoint metadata.",
    )
    parser.add_argument(
        "--input-mode",
        type=str,
        default="auto",
        choices=["auto", "gray1", "gray3", "rgb"],
        help="Override preprocessing mode. auto uses checkpoint metadata when available.",
    )
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--max-images", type=int, default=0)

    parser.add_argument(
        "--detect-face",
        action="store_true",
        help="Run UltraFace detection before age classification.",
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


def infer_age_loss_type(checkpoint, state_dict, requested_loss_type):
    if requested_loss_type in {"ce", "ordinal"}:
        return requested_loss_type

    metadata_loss_type = checkpoint.get("age_loss_type") if isinstance(checkpoint, dict) else None
    if metadata_loss_type in {"ce", "ordinal"}:
        return metadata_loss_type

    age_weight = state_dict.get("age_head.weight")
    age_bias = state_dict.get("age_head.bias")
    if age_weight is not None and age_bias is not None and age_weight.ndim == 2 and age_bias.ndim == 1:
        if age_weight.shape[0] > age_weight.shape[1]:
            return "ordinal"
    return "ce"


def infer_age_num_classes(checkpoint, state_dict, age_num_classes, loss_type):
    if age_num_classes is not None:
        return age_num_classes

    if loss_type == "ordinal":
        metadata_age_num_classes = checkpoint.get("age_num_classes") if isinstance(checkpoint, dict) else None
        if metadata_age_num_classes is not None:
            return int(metadata_age_num_classes)

        age_bias = state_dict.get("age_head.bias")
        if age_bias is None:
            raise KeyError("Could not infer ordinal age classes from checkpoint state dict")
        return int(age_bias.shape[0]) + 1

    age_weight = state_dict.get("age_head.weight")
    if age_weight is None:
        raise KeyError("Could not infer age classes from checkpoint state dict")
    return int(age_weight.shape[0])


def build_age_model_from_checkpoint(checkpoint_path, device, age_num_classes=None, loss_type="auto"):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    state_dict = sanitize_state_dict(state_dict)

    loss_type = infer_age_loss_type(checkpoint, state_dict, loss_type)
    age_num_classes = infer_age_num_classes(checkpoint, state_dict, age_num_classes, loss_type)

    input_channels = infer_input_channels_from_state_dict(state_dict)
    preprocess_mode = resolve_preprocess_mode(
        "auto",
        input_channels,
        checkpoint.get("input_mode") if isinstance(checkpoint, dict) else None,
    )

    model = MobileNetV3AgeClassifier(
        age_num_classes,
        input_channels=input_channels,
        pretrained=False,
        loss_type=loss_type,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    model.preprocess_mode = preprocess_mode
    return model, age_num_classes, loss_type


def age_outputs_to_probs(age_outputs, age_num_classes, loss_type):
    if loss_type != "ordinal":
        return torch.softmax(age_outputs, dim=1)

    threshold_probs = torch.sigmoid(age_outputs)
    class_probs = [1.0 - threshold_probs[:, 0]]
    for idx in range(1, age_num_classes - 1):
        class_probs.append(threshold_probs[:, idx - 1] - threshold_probs[:, idx])
    class_probs.append(threshold_probs[:, -1])
    class_probs = torch.stack(class_probs, dim=1)
    class_probs = class_probs.clamp_min(0.0)
    class_probs = class_probs / class_probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return class_probs


def decode_age_outputs(age_outputs, age_num_classes, loss_type):
    age_probs = age_outputs_to_probs(age_outputs, age_num_classes, loss_type)
    age_ids = age_probs.argmax(dim=1)
    age_confs = age_probs.gather(1, age_ids.unsqueeze(1)).squeeze(1)
    return age_ids, age_confs, age_probs


def format_prediction(age_name, age_conf):
    return f"age={age_name} {age_conf:.2f}"


def make_class_dir_name(age_id, age_name):
    safe_name = age_name.replace("/", "_").replace("\\", "_")
    return f"{age_id}_{safe_name}"


def get_relative_parent(image_path, image_dir=None):
    if image_dir is None:
        return Path()
    try:
        return image_path.relative_to(image_dir).parent
    except ValueError:
        return Path()


def build_save_path(output_dir, class_dir_name, image_path, image_dir=None):
    relative_parent = get_relative_parent(image_path, image_dir)
    return output_dir / class_dir_name / relative_parent / f"pred_{image_path.name}"


def build_face_crop_save_path(output_dir, class_dir_name, image_path, face_idx, image_dir=None):
    relative_parent = get_relative_parent(image_path, image_dir)
    file_name = f"{image_path.stem}__face{face_idx:02d}{image_path.suffix}"
    return output_dir / class_dir_name / relative_parent / file_name


def build_annotated_save_path(output_dir, image_path, image_dir=None):
    relative_parent = get_relative_parent(image_path, image_dir)
    return output_dir / "annotated" / relative_parent / image_path.name


def resolve_providers(device):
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


def classify_face(model, face_bgr, img_h, img_w, input_mode, device):
    input_tensor = torch.from_numpy(preprocess_face_crop(face_bgr, img_h, img_w, input_mode)).to(device)
    age_outputs = model(input_tensor)
    age_ids, age_confs, _age_probs = decode_age_outputs(
        age_outputs,
        model.age_num_classes,
        model.loss_type,
    )
    age_id = int(age_ids[0].item())
    return {
        "age_id": age_id,
        "age_conf": float(age_confs[0].item()),
    }


def run_whole_image_mode(args, model, preprocess_mode, age_names, image_paths):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir_root = Path(args.image_dir) if args.image_dir is not None else None

    print(f"loaded model: {args.model_path}")
    print(f"preprocess mode: {preprocess_mode}")
    print(f"loss type: {model.loss_type}")
    print(f"images to infer: {len(image_paths)}")

    device = next(model.parameters()).device
    with torch.no_grad():
        for idx, image_path in enumerate(image_paths, start=1):
            tensor = preprocess_pil_image(
                image_path,
                args.img_h,
                args.img_w,
                input_mode=preprocess_mode,
            ).to(device)
            age_outputs = model(tensor)
            age_ids, age_confs, _age_probs = decode_age_outputs(
                age_outputs,
                model.age_num_classes,
                model.loss_type,
            )
            age_id = int(age_ids[0].item())
            age_conf = float(age_confs[0].item())

            text = format_prediction(age_names[age_id], age_conf)
            class_dir_name = make_class_dir_name(age_id, age_names[age_id])
            save_path = build_save_path(output_dir, class_dir_name, image_path, image_dir_root)
            annotate_and_save(image_path, [text], save_path)
            print(f"[{idx}/{len(image_paths)}] {image_path.name} -> {save_path} | {text}")


def run_face_detector_mode(args, model, preprocess_mode, age_names, image_paths):
    providers = resolve_providers(args.device)
    det_input_size = parse_input_size(args.det_input_size)
    det_priors = generate_priors(det_input_size)
    detector_session = make_session(args.det_model_path, providers)
    detector_input_name = detector_session.get_inputs()[0].name
    font = load_font(args.font_path, args.font_size)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir_root = Path(args.image_dir) if args.image_dir is not None else None

    print(f"loaded model: {args.model_path}")
    print(f"preprocess mode: {preprocess_mode}")
    print(f"loss type: {model.loss_type}")
    print(f"detector: {args.det_model_path}")
    print(f"providers: {providers}")
    print(f"images to infer: {len(image_paths)}")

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

            results = []
            cls_time_for_image = 0.0
            for face_idx, (box, face_conf) in enumerate(zip(boxes, probs), start=1):
                x1, y1, x2, y2 = [int(v) for v in box]
                if min(x2 - x1, y2 - y1) < args.min_face_size:
                    continue

                face_crop, expanded_box = crop_face(image_bgr, box, args.face_margin)
                if face_crop is None:
                    continue

                cls_start = time.perf_counter()
                cls_result = classify_face(
                    model,
                    face_crop,
                    args.img_h,
                    args.img_w,
                    preprocess_mode,
                    device,
                )
                cls_elapsed_ms = (time.perf_counter() - cls_start) * 1000.0
                cls_time_for_image += cls_elapsed_ms

                age_name = age_names[cls_result["age_id"]]
                class_dir_name = make_class_dir_name(cls_result["age_id"], age_name)
                label = f"{age_name} {cls_result['age_conf']:.2f}"
                results.append(
                    {
                        "box": tuple(int(v) for v in expanded_box),
                        "label": label,
                    }
                )

                crop_save_path = build_face_crop_save_path(
                    output_dir,
                    class_dir_name,
                    image_path,
                    face_idx,
                    image_dir_root,
                )
                crop_save_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(crop_save_path), face_crop)

                print(
                    f"[{idx}/{len(image_paths)}] {image_path.name} face#{face_idx} "
                    f"{expanded_box[0]},{expanded_box[1]},{expanded_box[2]},{expanded_box[3]} "
                    f"| det={float(face_conf):.2f} | {label} | crop={crop_save_path}"
                )

            total_cls_ms += cls_time_for_image
            total_faces += len(results)

            annotated = draw_annotations(image_bgr, results, font)
            annotated_save_path = build_annotated_save_path(output_dir, image_path, image_dir_root)
            annotated_save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(annotated_save_path), annotated)
            print(
                f"[{idx}/{len(image_paths)}] {image_path.name} -> {annotated_save_path} "
                f"| faces={len(results)} | det={det_elapsed_ms:.2f} ms | cls={cls_time_for_image:.2f} ms"
            )

            if args.show:
                cv2.imshow("face_age_pth", annotated)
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
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, age_num_classes, loss_type = build_age_model_from_checkpoint(
        args.model_path,
        device=device,
        age_num_classes=args.age_num_classes,
        loss_type=args.loss_type,
    )
    preprocess_mode = resolve_preprocess_mode(
        args.input_mode,
        getattr(model, "input_channels", 3),
        getattr(model, "preprocess_mode", None),
    )
    model.loss_type = loss_type

    age_names = parse_label_names(args.age_names, age_num_classes, "age")
    image_paths = collect_image_paths(
        image=args.image,
        image_dir=args.image_dir,
        recursive=args.recursive,
        max_images=args.max_images,
    )

    if args.detect_face:
        run_face_detector_mode(args, model, preprocess_mode, age_names, image_paths)
    else:
        run_whole_image_mode(args, model, preprocess_mode, age_names, image_paths)


if __name__ == "__main__":
    main()

'''
/home/xdu/anaconda3/envs/simlingo/bin/python \
  /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/infer_age_pth.py \
  --image-dir /home/xdu/智能座舱项目/DMS_OMS/dms-v1/debug_out-03262/age_gender \
  --model-path /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/model/best_mobilenetv3_small_age_only_raw_4source_8_2_c2_40000_ordinal_gray3_ordinal.pth \
  --output-dir /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/output/age_pth \
  --device cuda \
  --age-names 0-6,8-16,18-100

/home/xdu/anaconda3/envs/simlingo/bin/python \
  /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/infer_age_pth.py \
  --image-dir /home/xdu/智能座舱项目/单目深度估计/Lite-Mono/extracted_batch/5分位/ir_proc \
  --model-path /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/model/best_mobilenetv3_small_age.pth \
  --output-dir /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/output/face_age_pth \
  --device cuda \
  --age-names 0-6,8-16,18-100 \
  --detect-face \
  --recursive
'''
