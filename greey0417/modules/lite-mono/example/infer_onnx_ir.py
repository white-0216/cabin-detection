#!/usr/bin/env python3
"""
ONNX runtime inference for a single Orbbec IR frame.

Requires: onnxruntime, pillow, numpy.
Example:
  python scripts/infer_onnx_ir.py \
    --onnx models/lite_mono.onnx \
    --ir extracted_batch/左罗右刘-夜晚/ir/000000.png  \
    --out_dir output/onnx_demo \
    --input_size 384 384


(simlingo) xdu@xdu:~/演示资料/单目深度估计/Lite-Mono$ python scripts/infer_single_ir.py   --ir extracted_batch/左罗右刘-夜晚/ir/000000.png   --depth_gt
 extracted_batch/左罗右刘-夜晚/depth/000000.png   --weights_folder tmp/lite-mono/models/weights_19   --output_dir output/single_demo
Raw -> AbsRel: 0.8174  RMSE: 0.7936 m  MAE: 0.6501 m
Scale+Shift -> AbsRel: 0.0193  RMSE: 0.0291 m  MAE: 0.0139 m
Saved depth to output/single_demo


"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

# Project root for colorize_depth helper
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.cm as cm
# from inference_orbbec import colorize_depth  # noqa: E402
import torch  # noqa: E402
from midas_loss import compute_scale_and_shift  # noqa: E402
def colorize_depth(depth_np):
    valid = depth_np[np.isfinite(depth_np) & (depth_np > 0)]
    if valid.size == 0:
        vmin, vmax = depth_np.min(), depth_np.max()
    else:
        vmin = valid.min()
        vmax = np.percentile(valid, 95)
    vmax = vmax if vmax > vmin else vmin + 1e-6

    normed = (depth_np - vmin) / (vmax - vmin)
    normed = np.clip(normed, 0.0, 1.0)
    return (cm.magma(normed)[..., :3] * 255).astype(np.uint8)

def parse_args():
    ap = argparse.ArgumentParser(description="Run ONNX Lite-Mono on one IR image.")
    ap.add_argument("--onnx", required=True, help="Path to exported ONNX model.")
    ap.add_argument("--ir", required=True, help="IR PNG path.")
    ap.add_argument("--depth_gt", help="Optional depth GT PNG (16-bit).")
    ap.add_argument("--out_dir", default="output/onnx_infer", help="Output directory.")
    ap.add_argument("--input_size", type=int, nargs=2, required=True, metavar=("H", "W"),
                    help="Model input size (must match export).")
    ap.add_argument("--depth_scale", type=float, default=0.001, help="Scale raw depth_gt (e.g., 0.001 for mm->m).")
    ap.add_argument("--invalid_depth", type=float, default=65535.0, help="Depth values >= this are treated invalid.")
    ap.add_argument("--providers", nargs="*", default=["CPUExecutionProvider"],
                    help="ORT execution providers list. Default: CPUExecutionProvider for stability.")
    return ap.parse_args()


def preprocess_ir(ir_path: Path, out_size):
    ir_np = np.array(Image.open(ir_path)).astype(np.float32)
    h0, w0 = ir_np.shape
    lo, hi = np.percentile(ir_np, [2, 98])
    if hi > lo:
        ir_np = (ir_np - lo) / (hi - lo)
    else:
        ir_np = ir_np - lo
    ir_np = np.clip(ir_np, 0.0, 1.0)
    ir_resized = np.array(Image.fromarray((ir_np * 255).astype(np.uint8)).resize(
        (out_size[1], out_size[0]), resample=Image.BILINEAR)).astype(np.float32) / 255.0
    ir_tensor = np.repeat(ir_resized[None, :, :], 3, axis=0)  # 3xH x W
    ir_tensor = ir_tensor[None, ...]  # 1x3xH x W
    return ir_tensor, (h0, w0)


def main():
    args = parse_args()
    providers = args.providers
    try:
        sess = ort.InferenceSession(str(args.onnx), providers=providers)
    except Exception as e:
        print(f"[Error] Failed to init ONNX Runtime with providers {providers}: {e}")
        print("Available providers:", ort.get_available_providers())
        return

    ir_tensor, (h0, w0) = preprocess_ir(Path(args.ir), args.input_size)

    inputs = {sess.get_inputs()[0].name: ir_tensor.astype(np.float32)}
    outputs = sess.run(None, inputs)

    # First output assumed to be disp; depth = 1/disp is not exported. Use simple inverse (no scaling).
    disp = outputs[0]  # 1x1xhxw or 1x1xHxW depending export
    disp = np.array(disp, dtype=np.float32)
    depth = np.where(disp > 1e-6, 1.0 / disp, 0.0)  # assumes min/max scaling baked in export

    # Upsample to original IR size for saving
    depth_img = Image.fromarray(depth.squeeze(0).squeeze(0))
    depth_up = depth_img.resize((w0, h0), resample=Image.BILINEAR)
    depth_np = np.array(depth_up, dtype=np.float32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.ir).stem
    np.save(out_dir / f"{stem}_pred_depth.npy", depth_np.astype(np.float32))
    Image.fromarray(colorize_depth(depth_np)).save(out_dir / f"{stem}_pred_depth.png")
    print(f"Saved depth to {out_dir}")

    # Metrics if GT provided
    if args.depth_gt:
        depth_gt_raw = np.array(Image.open(args.depth_gt)).astype(np.float32)
        depth_gt_raw[depth_gt_raw >= args.invalid_depth] = 0.0
        depth_gt_m = depth_gt_raw * args.depth_scale

        depth_pred_t = torch.from_numpy(depth_np).unsqueeze(0).unsqueeze(0)
        depth_gt_t = torch.from_numpy(depth_gt_m).unsqueeze(0).unsqueeze(0)
        valid_mask = torch.isfinite(depth_gt_t) & (depth_gt_t > 0)
        if valid_mask.any():
            diff = depth_pred_t - depth_gt_t
            abs_err = torch.abs(diff)
            mae = abs_err[valid_mask].mean().item()
            abs_rel = (abs_err[valid_mask] / torch.clamp(depth_gt_t[valid_mask], min=1e-6)).mean().item()
            rmse = torch.sqrt((diff[valid_mask] ** 2).mean()).item()

            depth_pred_full = depth_pred_t.squeeze(1)
            depth_gt_full = depth_gt_t.squeeze(1)
            mask_full = valid_mask.squeeze(1)
            scale, shift = compute_scale_and_shift(depth_pred_full, depth_gt_full, mask_full)
            aligned = scale.view(-1, 1, 1) * depth_pred_full + shift.view(-1, 1, 1)
            valid_aligned = mask_full & torch.isfinite(aligned)
            diff_ss = aligned - depth_gt_full
            mae_ss = torch.abs(diff_ss)[valid_aligned].mean().item()
            abs_rel_ss = (torch.abs(diff_ss)[valid_aligned] /
                          torch.clamp(depth_gt_full[valid_aligned], min=1e-6)).mean().item()
            rmse_ss = torch.sqrt((diff_ss[valid_aligned] ** 2).mean()).item()

            print(f"Raw -> AbsRel: {abs_rel:.4f}  RMSE: {rmse:.4f} m  MAE: {mae:.4f} m")
            print(f"Scale+Shift params: scale={scale.item():.6f}, shift={shift.item():.6f}")
            print(f"Scale+Shift -> AbsRel: {abs_rel_ss:.4f}  RMSE: {rmse_ss:.4f} m  MAE: {mae_ss:.4f} m")
        else:
            print("No valid depth_gt pixels; metrics skipped.")


if __name__ == "__main__":
    main()

# python infer_onnx_ir.py   --onnx /home/xdu/智能座舱项目/DMS_OMS/models/lite-mono/lite_mono_full.onnx   --ir ../000000_ir.png   --depth_gt ../000000_depth.png   --out_dir onnx_demo   --input_size 384 384   --depth_scale 0.001   --invalid_depth 65535   --providers CPUExecutionProvider