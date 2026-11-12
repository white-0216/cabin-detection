from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_GRAY_MEAN = 0.3556
DEFAULT_GRAY_STD = 0.2785
DEFAULT_RGB_MEAN = (0.485, 0.456, 0.406)
DEFAULT_RGB_STD = (0.229, 0.224, 0.225)
DEFAULT_MEAN = DEFAULT_GRAY_MEAN
DEFAULT_STD = DEFAULT_GRAY_STD
VALID_INPUT_MODES = {"gray1", "gray3", "rgb"}


class MobileNetV3AgeGender(nn.Module):
    def __init__(
        self,
        age_num_classes,
        gender_num_classes,
        input_channels=3,
        pretrained=False,
    ):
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
        self.age_head = nn.Linear(in_features, age_num_classes)
        self.gender_head = nn.Linear(in_features, gender_num_classes)
        self.input_channels = input_channels
        self.preprocess_mode = "gray1" if input_channels == 1 else "rgb"

    def forward(self, x):
        features = self.backbone(x)
        age_logits = self.age_head(features)
        gender_logits = self.gender_head(features)
        return age_logits, gender_logits


def sanitize_state_dict(state_dict):
    sanitized = {}
    for key, value in state_dict.items():
        new_key = key[7:] if key.startswith("module.") else key
        sanitized[new_key] = value
    return sanitized


def infer_num_classes_from_state_dict(state_dict):
    age_key = "age_head.weight"
    gender_key = "gender_head.weight"
    if age_key not in state_dict or gender_key not in state_dict:
        raise KeyError("Could not infer class counts from checkpoint state dict")
    return state_dict[age_key].shape[0], state_dict[gender_key].shape[0]


def infer_input_channels_from_state_dict(state_dict):
    stem_key = "backbone.conv_stem.weight"
    if stem_key not in state_dict:
        raise KeyError("Could not infer input channels from checkpoint state dict")
    return int(state_dict[stem_key].shape[1])


def validate_input_mode(input_mode):
    if input_mode not in VALID_INPUT_MODES:
        raise ValueError(f"Unsupported input_mode: {input_mode}")
    return input_mode


def get_default_stats(input_mode):
    input_mode = validate_input_mode(input_mode)
    if input_mode == "gray1":
        return [DEFAULT_GRAY_MEAN], [DEFAULT_GRAY_STD]
    if input_mode == "gray3":
        return [DEFAULT_GRAY_MEAN] * 3, [DEFAULT_GRAY_STD] * 3
    return list(DEFAULT_RGB_MEAN), list(DEFAULT_RGB_STD)


def get_num_channels_from_mode(input_mode):
    return 1 if validate_input_mode(input_mode) == "gray1" else 3


def _normalize_stats(values, channels, default_values):
    if values is None:
        return list(default_values)
    if isinstance(values, (int, float)):
        return [float(values)] * channels

    normalized = [float(value) for value in values]
    if len(normalized) == 1 and channels > 1:
        return normalized * channels
    if len(normalized) != channels:
        raise ValueError(f"Expected {channels} normalize values, got {len(normalized)}")
    return normalized


def resolve_normalize_stats(input_mode, mean=None, std=None):
    default_mean, default_std = get_default_stats(input_mode)
    channels = get_num_channels_from_mode(input_mode)
    return (
        _normalize_stats(mean, channels, default_mean),
        _normalize_stats(std, channels, default_std),
    )


def resolve_preprocess_mode(input_mode, input_channels, metadata_input_mode=None):
    if input_mode != "auto":
        return validate_input_mode(input_mode)
    if metadata_input_mode in VALID_INPUT_MODES:
        return metadata_input_mode
    return "gray1" if input_channels == 1 else "rgb"


def convert_image_mode(image, input_mode):
    input_mode = validate_input_mode(input_mode)
    if input_mode == "gray1":
        return image.convert("L")
    if input_mode == "gray3":
        return image.convert("L").convert("RGB")
    return image.convert("RGB")


def load_checkpoint_state(checkpoint_path, map_location="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    return checkpoint, sanitize_state_dict(state_dict)


def build_model_from_checkpoint(
    checkpoint_path,
    device,
    age_num_classes=None,
    gender_num_classes=None,
):
    checkpoint, state_dict = load_checkpoint_state(checkpoint_path, map_location=device)
    if age_num_classes is None or gender_num_classes is None:
        inferred_age, inferred_gender = infer_num_classes_from_state_dict(state_dict)
        age_num_classes = inferred_age if age_num_classes is None else age_num_classes
        gender_num_classes = inferred_gender if gender_num_classes is None else gender_num_classes

    input_channels = infer_input_channels_from_state_dict(state_dict)
    preprocess_mode = resolve_preprocess_mode(
        "auto",
        input_channels,
        checkpoint.get("input_mode") if isinstance(checkpoint, dict) else None,
    )

    model = MobileNetV3AgeGender(
        age_num_classes,
        gender_num_classes,
        input_channels=input_channels,
        pretrained=False,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    model.preprocess_mode = preprocess_mode
    return model, checkpoint, age_num_classes, gender_num_classes


def make_preprocess_transform(img_h, img_w, input_mode="gray1", mean=None, std=None):
    mean, std = resolve_normalize_stats(input_mode, mean=mean, std=std)
    return transforms.Compose(
        [
            transforms.Resize((img_h, img_w)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def preprocess_pil_image(image_path, img_h, img_w, input_mode="gray1", mean=None, std=None):
    image = convert_image_mode(Image.open(image_path), input_mode)
    transform = make_preprocess_transform(
        img_h,
        img_w,
        input_mode=input_mode,
        mean=mean,
        std=std,
    )
    tensor = transform(image).unsqueeze(0)
    return tensor


def preprocess_numpy_for_onnx(image_path, img_h, img_w, input_mode="gray1", mean=None, std=None):
    tensor = preprocess_pil_image(
        image_path,
        img_h,
        img_w,
        input_mode=input_mode,
        mean=mean,
        std=std,
    )
    return tensor.numpy().astype(np.float32)


def preprocess_uint8_for_rknn(image_path, img_h, img_w, input_mode="gray1"):
    image = convert_image_mode(Image.open(image_path), input_mode)
    image = image.resize((img_w, img_h))
    array = np.array(image, dtype=np.uint8)
    if input_mode == "gray1":
        return array.reshape(1, 1, img_h, img_w)
    return np.transpose(array, (2, 0, 1)).reshape(1, 3, img_h, img_w)


def get_rknn_normalize_config(input_mode):
    mean, std = resolve_normalize_stats(input_mode)
    mean_values = [[255.0 * value for value in mean]]
    std_values = [[255.0 * value for value in std]]
    return mean_values, std_values


def attach_onnx_metadata(onnx_path, metadata):
    import onnx

    model = onnx.load(onnx_path)
    del model.metadata_props[:]
    for key, value in metadata.items():
        prop = model.metadata_props.add()
        prop.key = str(key)
        prop.value = str(value)
    onnx.save(model, onnx_path)


def collect_image_paths(image=None, image_dir=None, recursive=False, max_images=0):
    image_paths = []

    if image is not None:
        image_path = Path(image)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        image_paths = [image_path]
    elif image_dir is not None:
        root = Path(image_dir)
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Image directory not found: {root}")
        iterator = root.rglob("*") if recursive else root.iterdir()
        image_paths = sorted(
            path for path in iterator
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    else:
        raise ValueError("Either image or image_dir must be provided")

    if max_images > 0:
        image_paths = image_paths[:max_images]
    return image_paths


def parse_label_names(names_arg, num_classes, prefix):
    if names_arg is None:
        return [f"{prefix}_{idx}" for idx in range(num_classes)]

    path = Path(names_arg)
    if path.exists():
        names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        names = [item.strip() for item in names_arg.split(",") if item.strip()]

    if len(names) != num_classes:
        raise ValueError(f"{prefix} names count {len(names)} does not match num_classes {num_classes}")
    return names


def softmax_numpy(logits):
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def format_prediction(age_name, age_conf, gender_name, gender_conf):
    return f"age={age_name} {age_conf:.2f} | gender={gender_name} {gender_conf:.2f}"


def annotate_and_save(image_path, text_lines, output_path):
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    line_height = 24
    box_height = 10 + line_height * len(text_lines)
    draw.rectangle((0, 0, image.width, box_height), fill=(0, 0, 0))

    y = 6
    for line in text_lines:
        draw.text((10, y), line, fill=(255, 64, 64), font=font)
        y += line_height

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
