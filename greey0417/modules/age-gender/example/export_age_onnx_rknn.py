import argparse
from pathlib import Path

import timm
import torch
import torch.nn as nn

from age_gender_common import (
    attach_onnx_metadata,
    get_rknn_normalize_config,
    infer_input_channels_from_state_dict,
    resolve_preprocess_mode,
    sanitize_state_dict,
)


class CoralAgeHead(nn.Module):
    def __init__(self, in_features, age_num_classes):
        super().__init__()
        if age_num_classes < 2:
            raise ValueError("Ordinal regression requires at least 2 age classes.")
        self.weight = nn.Parameter(torch.empty(in_features, 1))
        self.bias = nn.Parameter(torch.zeros(age_num_classes - 1))
        nn.init.normal_(self.weight, mean=0.0, std=0.01)

    def forward(self, features):
        base = features @ self.weight
        return base + self.bias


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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export an age checkpoint to ONNX and optional RKNN."
    )
    parser.add_argument("--model-path", type=str, required=True, help="Checkpoint .pth path")
    parser.add_argument(
        "--onnx-path",
        type=str,
        default=None,
        help="Output ONNX path. Defaults to <model-path stem>.onnx",
    )
    parser.add_argument(
        "--export-rknn",
        action="store_true",
        help="Also export an RKNN model from the exported ONNX",
    )
    parser.add_argument(
        "--rknn-path",
        type=str,
        default=None,
        help="Output RKNN path. Defaults to <onnx-path stem>.rknn when --export-rknn is enabled",
    )
    parser.add_argument("--img_h", type=int, default=128)
    parser.add_argument("--img_w", type=int, default=96)
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument("--age-num-classes", type=int, default=None)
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
        help="Override checkpoint metadata when needed. gray3 keeps 3-channel grayscale replication.",
    )
    parser.add_argument(
        "--dynamic-batch",
        action="store_true",
        help="Export ONNX with dynamic batch axis. Not supported when exporting RKNN.",
    )
    parser.add_argument("--target", type=str, default="rk3576", help="RKNN target platform")
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Enable INT8 quantization when exporting RKNN",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Calibration dataset txt for RKNN quantization",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable RKNN verbose logging")
    return parser.parse_args()


def resolve_output_paths(model_path, onnx_path, export_rknn, rknn_path):
    model_path = Path(model_path)
    onnx_path = Path(onnx_path) if onnx_path else model_path.with_suffix(".onnx")
    resolved_rknn_path = None
    if export_rknn:
        resolved_rknn_path = Path(rknn_path) if rknn_path else onnx_path.with_suffix(".rknn")
    return onnx_path, resolved_rknn_path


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
    metadata_input_mode = checkpoint.get("input_mode") if isinstance(checkpoint, dict) else None
    preprocess_mode = resolve_preprocess_mode("auto", input_channels, metadata_input_mode)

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


def export_onnx_model(model, onnx_path, img_h, img_w, age_num_classes, loss_type, opset=12, dynamic_batch=False):
    model = model.to("cpu").eval()
    input_channels = getattr(model, "input_channels", 3)
    input_mode = getattr(model, "preprocess_mode", "rgb")
    dummy_input = torch.randn(1, input_channels, img_h, img_w, device="cpu")

    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["input"],
        output_names=["age_logits"],
        opset_version=opset,
        do_constant_folding=True,
        dynamic_axes=(
            {
                "input": {0: "batch"},
                "age_logits": {0: "batch"},
            }
            if dynamic_batch
            else None
        ),
    )
    attach_onnx_metadata(
        str(onnx_path),
        {
            "input_channels": input_channels,
            "input_mode": input_mode,
            "age_num_classes": age_num_classes,
            "age_loss_type": loss_type,
            "age_output_type": "ordinal_logits" if loss_type == "ordinal" else "class_logits",
            "ordinal_num_thresholds": age_num_classes - 1 if loss_type == "ordinal" else 0,
            "img_h": img_h,
            "img_w": img_w,
        },
    )
    print(f"ONNX exported to: {onnx_path}")
    print(
        f"ONNX metadata: input_mode={input_mode}, input_channels={input_channels}, "
        f"age_num_classes={age_num_classes}, loss_type={loss_type}"
    )
    return input_channels, input_mode


def export_rknn_model(
    onnx_path,
    rknn_path,
    target,
    input_mode,
    quantize=False,
    dataset=None,
    verbose=False,
):
    try:
        from rknn.api import RKNN
    except Exception as exc:
        raise RuntimeError("rknn-toolkit2 not available. Install it before exporting RKNN.") from exc

    if quantize and not dataset:
        raise ValueError("--dataset is required when --quantize is enabled")

    mean_values, std_values = get_rknn_normalize_config(input_mode)
    rknn = RKNN(verbose=verbose)
    try:
        print("Config RKNN...")
        config_kwargs = {
            "target_platform": target,
            "mean_values": mean_values,
            "std_values": std_values,
        }
        if quantize:
            config_kwargs["quantized_dtype"] = "w8a8"
        ret = rknn.config(**config_kwargs)
        if ret != 0:
            raise RuntimeError(f"rknn.config failed: {ret}")

        print("Load ONNX for RKNN...")
        ret = rknn.load_onnx(model=str(onnx_path))
        if ret != 0:
            raise RuntimeError(f"rknn.load_onnx failed: {ret}")

        print("Build RKNN...")
        build_kwargs = {"do_quantization": quantize}
        if quantize:
            build_kwargs["dataset"] = dataset
        ret = rknn.build(**build_kwargs)
        if ret != 0:
            raise RuntimeError(f"rknn.build failed: {ret}")

        rknn_path = Path(rknn_path)
        rknn_path.parent.mkdir(parents=True, exist_ok=True)
        print("Export RKNN...")
        ret = rknn.export_rknn(str(rknn_path))
        if ret != 0:
            raise RuntimeError(f"rknn.export_rknn failed: {ret}")
    finally:
        rknn.release()

    print(f"RKNN exported to: {rknn_path}")
    print(f"RKNN preprocess: input_mode={input_mode}, mean_values={mean_values}, std_values={std_values}")


def main():
    args = parse_args()
    if args.quantize and not args.export_rknn:
        raise ValueError("--quantize requires --export-rknn")
    if args.dataset and not args.export_rknn:
        raise ValueError("--dataset is only used together with --export-rknn")
    if args.export_rknn and args.dynamic_batch:
        raise ValueError("--dynamic-batch is not supported when exporting RKNN")

    onnx_path, rknn_path = resolve_output_paths(
        args.model_path,
        args.onnx_path,
        args.export_rknn,
        args.rknn_path,
    )

    model, age_num_classes, loss_type = build_age_model_from_checkpoint(
        args.model_path,
        device=torch.device("cpu"),
        age_num_classes=args.age_num_classes,
        loss_type=args.loss_type,
    )
    input_channels = getattr(model, "input_channels", 3)
    checkpoint_mode = getattr(model, "preprocess_mode", None)
    resolved_input_mode = resolve_preprocess_mode(args.input_mode, input_channels, checkpoint_mode)
    model.preprocess_mode = resolved_input_mode

    print(f"loaded checkpoint: {args.model_path}")
    print(f"resolved input_mode: {resolved_input_mode}")
    print(f"input_channels: {input_channels}")
    print(f"age_num_classes: {age_num_classes}")
    print(f"loss_type: {loss_type}")

    export_onnx_model(
        model,
        onnx_path,
        args.img_h,
        args.img_w,
        age_num_classes,
        loss_type=loss_type,
        opset=args.opset,
        dynamic_batch=args.dynamic_batch,
    )

    if args.export_rknn:
        export_rknn_model(
            onnx_path=onnx_path,
            rknn_path=rknn_path,
            target=args.target,
            input_mode=resolved_input_mode,
            quantize=args.quantize,
            dataset=args.dataset,
            verbose=args.verbose,
        )


if __name__ == "__main__":
    main()
'''
python /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/export_age_onnx_rknn.py \
  --model-path /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/model/best_mobilenetv3_small_age_only_raw_4source_8_2_c2_40000_ordinal_gray3_ordinal.pth \
  --onnx-path /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/model/best_mobilenetv3_small_age_only_raw_4source_8_2_c2_40000_ordinal_gray3_ordinal.onnx \
  --export-rknn \
  --rknn-path /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/model/best_mobilenetv3_small_age_only_raw_4source_8_2_c2_40000_ordinal_gray3_ordinal.rknn \
  --input-mode gray3 \
  --loss-type ordinal \
  --target rk3576


'''