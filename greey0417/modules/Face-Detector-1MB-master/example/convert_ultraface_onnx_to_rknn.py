#!/usr/bin/env python3
"""Convert UltraFace ONNX models to RKNN."""

import argparse
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert version-slim-320_simplified.onnx to RKNN."
    )
    parser.add_argument(
        "--onnx-model",
        default="models/Face-Detector-1MB-master/version-slim-320_simplified.onnx",
        help="Path to the ONNX model.",
    )
    parser.add_argument(
        "--rknn-model",
        default="models/Face-Detector-1MB-master/version-slim-320_simplified.rknn",
        help="Path to the output RKNN model.",
    )
    parser.add_argument(
        "--target-platform",
        default="rk3576",
        help="Rockchip target platform, for example rk3568/rk3588/rv1106.",
    )
    parser.add_argument(
        "--input-name",
        default=None,
        help="Optional input tensor name override. Usually leave unset.",
    )
    parser.add_argument(
        "--input-size",
        default=None,
        help="Optional input tensor shape override in 'c,h,w' format. Usually leave unset.",
    )
    parser.add_argument(
        "--mean-values",
        default="127,127,127",
        help="Mean values in 'r,g,b' format.",
    )
    parser.add_argument(
        "--std-values",
        default="128,128,128",
        help="Std values in 'r,g,b' format.",
    )
    parser.add_argument(
        "--reorder-channel",
        default="2 1 0",
        help="Channel reorder rule applied by RKNN config. Use empty string to disable.",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Enable post-training quantization.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Dataset txt file used for quantization. One image path per line.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable RKNN verbose logging.",
    )
    return parser.parse_args()


def parse_number_list(text):
    return [float(v.strip()) for v in text.split(",")]


def parse_input_size(text):
    return [int(v.strip()) for v in text.split(",")]


def build_base_config_kwargs(args):
    return {
        "target_platform": args.target_platform,
        "mean_values": [parse_number_list(args.mean_values)],
        "std_values": [parse_number_list(args.std_values)],
    }


def normalize_reorder_channel(text):
    normalized = " ".join(text.replace(",", " ").split())
    if not normalized:
        return ""
    return normalized


def build_config_candidates(args):
    base = build_base_config_kwargs(args)
    reorder_channel = normalize_reorder_channel(args.reorder_channel)
    if not reorder_channel:
        return [base]

    candidates = []
    if reorder_channel == "2 1 0":
        # rknn-toolkit2 2.3.x uses quant_img_RGB2BGR instead of reorder_channel.
        candidates.append({**base, "quant_img_RGB2BGR": True})
        candidates.append({**base, "reorder_channel": reorder_channel})
    elif reorder_channel == "0 1 2":
        candidates.append({**base, "quant_img_RGB2BGR": False})
        candidates.append({**base, "reorder_channel": reorder_channel})
    else:
        candidates.append({**base, "reorder_channel": reorder_channel})
        candidates.append(base)
    return candidates


def config_rknn(rknn, args):
    last_error = None
    for config_kwargs in build_config_candidates(args):
        try:
            ret = rknn.config(**config_kwargs)
        except Exception as exc:  # rknn-toolkit raises ValueError for unsupported keys.
            last_error = exc
            unsupported = config_kwargs.keys() - build_base_config_kwargs(args).keys()
            if unsupported:
                print(f"config fallback: unsupported options {sorted(unsupported)}, retrying...")
                continue
            raise
        if ret != 0:
            raise RuntimeError(f"rknn.config failed with code {ret}")
        return
    if last_error is not None:
        raise last_error


def main():
    args = parse_args()
    onnx_model = Path(args.onnx_model)
    rknn_model = Path(args.rknn_model)

    if not onnx_model.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_model}")
    if args.quantize and not args.dataset:
        raise ValueError("--quantize requires --dataset")

    try:
        from rknn.api import RKNN
    except ImportError as exc:
        print("Failed to import rknn.api. Install rknn-toolkit2 first.", file=sys.stderr)
        raise SystemExit(1) from exc

    rknn = RKNN(verbose=args.verbose)
    try:
        print("--> Config RKNN")
        config_rknn(rknn, args)

        print("--> Load ONNX")
        load_kwargs = {"model": str(onnx_model)}
        if args.input_name is not None or args.input_size is not None:
            if args.input_name is None or args.input_size is None:
                raise ValueError("--input-name and --input-size must be provided together")
            load_kwargs["inputs"] = [args.input_name]
            load_kwargs["input_size_list"] = [parse_input_size(args.input_size)]
        ret = rknn.load_onnx(**load_kwargs)
        if ret != 0:
            raise RuntimeError(f"rknn.load_onnx failed with code {ret}")

        print("--> Build RKNN")
        do_quantization = args.quantize
        build_kwargs = {"do_quantization": do_quantization}
        if do_quantization:
            build_kwargs["dataset"] = args.dataset
        ret = rknn.build(**build_kwargs)
        if ret != 0:
            raise RuntimeError(f"rknn.build failed with code {ret}")

        rknn_model.parent.mkdir(parents=True, exist_ok=True)
        print("--> Export RKNN")
        ret = rknn.export_rknn(str(rknn_model))
        if ret != 0:
            raise RuntimeError(f"rknn.export_rknn failed with code {ret}")

        print(f"done: {rknn_model}")
        if do_quantization:
            print(f"quantization dataset: {args.dataset}")
    finally:
        rknn.release()


if __name__ == "__main__":
    main()
