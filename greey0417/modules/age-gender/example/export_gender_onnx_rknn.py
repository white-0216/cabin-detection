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


VALID_MODEL_VARIANTS = ("small", "large")


def normalize_model_variant(model_variant):
    if model_variant not in VALID_MODEL_VARIANTS:
        raise ValueError(
            f"Unsupported model_variant: {model_variant}. Expected one of {VALID_MODEL_VARIANTS}."
        )
    return model_variant


class MobileNetV3GenderClassifier(nn.Module):
    def __init__(self, gender_num_classes, input_channels=3, model_variant="small", pretrained=False):
        super().__init__()
        model_variant = normalize_model_variant(model_variant)
        backbone = timm.create_model(f"mobilenetv3_{model_variant}_100", pretrained=pretrained)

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
        self.model_variant = model_variant
        self.preprocess_mode = "gray1" if input_channels == 1 else "rgb"

    def forward(self, x):
        features = self.backbone(x)
        return self.gender_head(features)



def parse_args():
    parser = argparse.ArgumentParser(
        description="Export a gender checkpoint to ONNX and optional RKNN without depending on export_gender_onnx.py."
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
    parser.add_argument("--gender-num-classes", type=int, default=None)
    parser.add_argument(
        "--model-variant",
        type=str,
        default="auto",
        choices=["auto", "small", "large"],
        help="Backbone variant. auto tries checkpoint metadata first, then infers from parameter shapes.",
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



def state_dict_matches_model(model, state_dict):
    model_state = model.state_dict()
    if set(model_state.keys()) != set(state_dict.keys()):
        return False
    for key, tensor in state_dict.items():
        if tuple(model_state[key].shape) != tuple(tensor.shape):
            return False
    return True



def infer_model_variant_from_state_dict(state_dict, input_channels, gender_num_classes):
    matches = []
    for model_variant in VALID_MODEL_VARIANTS:
        candidate = MobileNetV3GenderClassifier(
            gender_num_classes,
            input_channels=input_channels,
            model_variant=model_variant,
            pretrained=False,
        )
        if state_dict_matches_model(candidate, state_dict):
            matches.append(model_variant)

    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"Checkpoint matches multiple model variants unexpectedly: {matches}. "
            "Please pass --model-variant explicitly."
        )

    classifier_shape = tuple(state_dict["gender_head.weight"].shape) if "gender_head.weight" in state_dict else None
    raise ValueError(
        "Could not infer model variant from checkpoint. "
        f"gender_head.weight shape={classifier_shape}. "
        "Please pass --model-variant small or --model-variant large explicitly."
    )



def build_gender_model_from_checkpoint(checkpoint_path, device, gender_num_classes=None, model_variant="auto"):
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

    metadata_variant = None
    if isinstance(checkpoint, dict):
        candidate_variant = checkpoint.get("model_variant")
        if candidate_variant in VALID_MODEL_VARIANTS:
            metadata_variant = candidate_variant

    if model_variant == "auto":
        resolved_model_variant = metadata_variant or infer_model_variant_from_state_dict(
            state_dict,
            input_channels,
            gender_num_classes,
        )
    else:
        resolved_model_variant = normalize_model_variant(model_variant)

    model = MobileNetV3GenderClassifier(
        gender_num_classes,
        input_channels=input_channels,
        model_variant=resolved_model_variant,
        pretrained=False,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    model.preprocess_mode = preprocess_mode
    model.model_variant = resolved_model_variant
    return model, gender_num_classes



def export_onnx_model(model, onnx_path, img_h, img_w, gender_num_classes, opset=12, dynamic_batch=False):
    model = model.to("cpu").eval()
    input_channels = getattr(model, "input_channels", 3)
    input_mode = getattr(model, "preprocess_mode", "rgb")
    model_variant = getattr(model, "model_variant", "unknown")
    dummy_input = torch.randn(1, input_channels, img_h, img_w, device="cpu")

    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["input"],
        output_names=["gender_logits"],
        opset_version=opset,
        do_constant_folding=True,
        dynamic_axes=(
            {
                "input": {0: "batch"},
                "gender_logits": {0: "batch"},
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
            "gender_num_classes": gender_num_classes,
            "model_variant": model_variant,
            "img_h": img_h,
            "img_w": img_w,
        },
    )
    print(f"ONNX exported to: {onnx_path}")
    print(
        f"ONNX metadata: input_mode={input_mode}, input_channels={input_channels}, "
        f"gender_num_classes={gender_num_classes}, model_variant={model_variant}"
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

    model, gender_num_classes = build_gender_model_from_checkpoint(
        args.model_path,
        device=torch.device("cpu"),
        gender_num_classes=args.gender_num_classes,
        model_variant=args.model_variant,
    )
    input_channels = getattr(model, "input_channels", 3)
    checkpoint_mode = getattr(model, "preprocess_mode", None)
    resolved_input_mode = resolve_preprocess_mode(args.input_mode, input_channels, checkpoint_mode)
    resolved_model_variant = getattr(model, "model_variant", "unknown")
    model.preprocess_mode = resolved_input_mode

    print(f"loaded checkpoint: {args.model_path}")
    print(f"resolved model_variant: {resolved_model_variant}")
    print(f"resolved input_mode: {resolved_input_mode}")
    print(f"input_channels: {input_channels}")
    print(f"gender_num_classes: {gender_num_classes}")

    export_onnx_model(
        model,
        onnx_path,
        args.img_h,
        args.img_w,
        gender_num_classes,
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
python /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/export_gender_onnx_rknn.py   --model-path /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/model/best_mobilenetv3_large_100_0324_gender_split_dataset_gray_3source_0325_random.pth   --onnx-path /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/model/mobilenetv3_large_100_0324_gender_split_dataset_gray_3source_0325_random.onnx   --export-rknn   --rknn-path /home/xdu/智能座舱项目/Train/MobileNetV3/age-gender/model/mobilenetv3_large_100_0324_gender_split_dataset_gray_3source_0325_random.rknn   --input-mode gray3   --target rk3576

RKNN preprocess: input_mode=gray3, mean_values=[[90.67800000000001, 90.67800000000001, 90.67800000000001]], std_values=[[71.01750000000001, 71.01750000000001, 71.01750000000001]]
'''