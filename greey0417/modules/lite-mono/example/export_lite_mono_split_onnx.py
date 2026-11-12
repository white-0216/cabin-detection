#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn


def parse_args():
    ap = argparse.ArgumentParser(description="Export Lite-Mono encoder/depth as split ONNX models.")
    ap.add_argument("--lite-mono-repo", required=True,
                    help="Path to the original Lite-Mono training repo.")
    ap.add_argument("--weights-folder", required=True,
                    help="Path to weights_N folder containing encoder.pth and depth.pth.")
    ap.add_argument("--output-dir", required=True,
                    help="Directory to write ONNX files and manifest.")
    ap.add_argument("--model",
                    choices=["lite-mono", "lite-mono-small", "lite-mono-tiny", "lite-mono-8m"],
                    help="Override model variant if not found in opt.json.")
    ap.add_argument("--height", type=int,
                    help="Override export height.")
    ap.add_argument("--width", type=int,
                    help="Override export width.")
    ap.add_argument("--opset", type=int, default=12,
                    help="ONNX opset version.")
    ap.add_argument("--export", choices=["encoder", "depth", "both"], default="both",
                    help="Which graph(s) to export.")
    ap.add_argument("--all-decoder-scales", action="store_true",
                    help="Export disp_0/1/2 instead of only disp_0.")
    ap.add_argument("--prefix", default="lite_mono_split",
                    help="Output file prefix.")
    ap.add_argument("--disable-xca", action="store_true",
                    help="Disable the XCA branch inside LGFI blocks before export.")
    return ap.parse_args()


def load_training_opt(weights_folder: Path):
    opt_path = weights_folder.parent / "opt.json"
    if opt_path.exists():
        with open(opt_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def import_lite_mono_modules(repo_root: Path):
    repo_root = repo_root.resolve()
    sys.path.insert(0, str(repo_root))
    import networks  # type: ignore
    return networks


class LGFINoXCA(nn.Module):
    def __init__(self, lgfi):
        super().__init__()
        self.norm = lgfi.norm
        self.pwconv1 = lgfi.pwconv1
        self.act = lgfi.act
        self.pwconv2 = lgfi.pwconv2
        self.gamma = lgfi.gamma
        self.drop_path = lgfi.drop_path

    def forward(self, x):
        input_ = x
        x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        x = input_ + self.drop_path(x)
        return x


def replace_lgfi_with_no_xca(module):
    replaced = 0
    for name, child in list(module.named_children()):
        if child.__class__.__name__ == "LGFI":
            setattr(module, name, LGFINoXCA(child))
            replaced += 1
        else:
            replaced += replace_lgfi_with_no_xca(child)
    return replaced


def build_models(networks, weights_folder: Path, args, train_opt):
    encoder_path = weights_folder / "encoder.pth"
    depth_path = weights_folder / "depth.pth"
    if not encoder_path.exists() or not depth_path.exists():
        raise FileNotFoundError(f"Missing encoder/depth weights under {weights_folder}")

    encoder_state = torch.load(encoder_path, map_location="cpu")
    depth_state = torch.load(depth_path, map_location="cpu")

    feed_height = args.height or encoder_state.get("height") or train_opt.get("height")
    feed_width = args.width or encoder_state.get("width") or train_opt.get("width")
    if feed_height is None or feed_width is None:
        raise ValueError("Height/width not found in weights or args; please provide --height/--width.")

    model_variant = args.model or train_opt.get("model", "lite-mono")
    drop_path = train_opt.get("drop_path", 0.2)
    scales = train_opt.get("scales", [0, 1, 2])

    encoder = networks.LiteMono(model=model_variant,
                                drop_path_rate=drop_path,
                                height=feed_height,
                                width=feed_width)
    encoder.load_state_dict({k: v for k, v in encoder_state.items() if k in encoder.state_dict()})
    encoder.eval()

    depth_decoder = networks.DepthDecoder(encoder.num_ch_enc, scales=scales)
    depth_decoder.load_state_dict(depth_state)
    depth_decoder.eval()

    if args.disable_xca:
        replaced = replace_lgfi_with_no_xca(encoder)
        print(f"[INFO] disable_xca enabled: replaced {replaced} LGFI block(s) with LGFINoXCA")

    return encoder, depth_decoder, int(feed_height), int(feed_width), list(scales), model_variant


class EncoderWrapper(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, image):
        feat0, feat1, feat2 = self.encoder(image)
        return feat0, feat1, feat2


class DepthWrapper(torch.nn.Module):
    def __init__(self, depth_decoder, export_scales):
        super().__init__()
        self.depth_decoder = depth_decoder
        self.export_scales = list(export_scales)

    def forward(self, feat0, feat1, feat2):
        outputs = self.depth_decoder([feat0, feat1, feat2])
        return tuple(outputs[("disp", scale)] for scale in self.export_scales)


def export_encoder(encoder, dummy_input, encoder_path: Path, opset: int):
    wrapper = EncoderWrapper(encoder)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy_input,
            str(encoder_path),
            input_names=["image"],
            output_names=["feat0", "feat1", "feat2"],
            opset_version=opset,
            do_constant_folding=True,
        )


def export_depth(depth_decoder, feature_tensors, depth_path: Path, export_scales, opset: int):
    wrapper = DepthWrapper(depth_decoder, export_scales)
    input_names = ["feat0", "feat1", "feat2"]
    output_names = [f"disp_{scale}" for scale in export_scales]
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            feature_tensors,
            str(depth_path),
            input_names=input_names,
            output_names=output_names,
            opset_version=opset,
            do_constant_folding=True,
        )


def tensor_shape_list(tensor):
    return [int(x) for x in tensor.shape]


def main():
    args = parse_args()
    weights_folder = Path(args.weights_folder).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_opt = load_training_opt(weights_folder)
    networks = import_lite_mono_modules(Path(args.lite_mono_repo).expanduser())
    encoder, depth_decoder, height, width, scales, model_variant = build_models(
        networks, weights_folder, args, train_opt)

    export_scales = scales if args.all_decoder_scales else [0]
    prefix = args.prefix
    if args.disable_xca and not prefix.endswith("_no_xca"):
        prefix = f"{prefix}_no_xca"
    encoder_path = output_dir / f"{prefix}_encoder.onnx"
    depth_path = output_dir / f"{prefix}_depth.onnx"
    manifest_path = output_dir / f"{prefix}_manifest.json"

    dummy_input = torch.randn(1, 3, height, width, dtype=torch.float32)
    with torch.no_grad():
        feat0, feat1, feat2 = encoder(dummy_input)
        decoder_outputs = depth_decoder([feat0, feat1, feat2])

    if args.export in ("encoder", "both"):
        export_encoder(encoder, dummy_input, encoder_path, args.opset)
        print(f"[OK] encoder ONNX: {encoder_path}")

    if args.export in ("depth", "both"):
        export_depth(depth_decoder, (feat0, feat1, feat2), depth_path, export_scales, args.opset)
        print(f"[OK] depth ONNX: {depth_path}")

    manifest = {
        "weights_folder": str(weights_folder),
        "model_variant": model_variant,
        "disable_xca": args.disable_xca,
        "input_shape": tensor_shape_list(dummy_input),
        "encoder_outputs": {
            "feat0": tensor_shape_list(feat0),
            "feat1": tensor_shape_list(feat1),
            "feat2": tensor_shape_list(feat2),
        },
        "depth_outputs": {
            f"disp_{scale}": tensor_shape_list(decoder_outputs[("disp", scale)])
            for scale in export_scales
        },
        "export_scales": export_scales,
        "opset": args.opset,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[OK] manifest: {manifest_path}")


if __name__ == "__main__":
    main()
