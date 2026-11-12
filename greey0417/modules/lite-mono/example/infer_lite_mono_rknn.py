#!/usr/bin/env python3
"""
RKNN inference for Lite-Mono (IR 输入).

板端推理:
  python infer_lite_mono_rknn.py \
    --model lite_mono_full.rknn \
    --ir 000000_ir.png \
    --input_size 384 384 \
    --target rk3588

PC 模拟（无板卡，使用 ONNX 构建）:
  python infer_lite_mono_rknn.py \
    --pc-sim \
    --onnx lite_mono_full.onnx \
    --ir 000000_ir.png \
    --input_size 384 384 \
    --target rk3588

带深度 GT 评测（同 infer_onnx_ir.py）:
  python infer_lite_mono_rknn.py \
    --pc-sim \
    --onnx lite_mono_full.onnx \
    --ir 000000_ir.png \
    --depth_gt 000000_depth.png \
    --depth_scale 0.001 \
    --invalid_depth 65535 \
    --input_size 384 384 \
    --target rk3576

python infer_lite_mono_rknn.py \
    --pc-sim \
    --onnx lite_mono_full.onnx \
  --ir 000000_ir.png \
 --depth_gt 000000_depth.png \
    --depth_scale 0.001 \
    --invalid_depth 5000 \
  --input_size 384 384 \
  --target rk3576 \
  --int8-input

"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.cm as cm
from PIL import Image
from rknn.api import RKNN

# 可选：评估指标依赖 torch，如需可按需启用
try:
    import torch
    from midas_loss import compute_scale_and_shift  # noqa: E402
except Exception:  # pragma: no cover
    torch = None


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


def preprocess_ir(ir_path: Path, size_hw, int8_input: bool):
    """Match ONNX脚本预处理；若 --int8-input 则输出 uint8 以配合 INT8 RKNN。"""
    ir_np = np.array(Image.open(ir_path)).astype(np.float32)
    lo, hi = np.percentile(ir_np, [2, 98])
    if hi > lo:
        ir_np = (ir_np - lo) / (hi - lo)
    else:
        ir_np = ir_np - lo
    ir_np = np.clip(ir_np, 0.0, 1.0)

    ir_resized_u8 = np.array(Image.fromarray((ir_np * 255).astype(np.uint8)).resize(
        (size_hw[1], size_hw[0]), resample=Image.BILINEAR)).astype(np.uint8)

    if int8_input:
        ir_tensor = np.repeat(ir_resized_u8[None, :, :], 3, axis=0).astype(np.uint8)
        return ir_tensor, ir_np.shape  # (3,H,W) uint8, 原图大小

    ir_resized = ir_resized_u8.astype(np.float32) / 255.0
    ir_tensor = np.repeat(ir_resized[None, :, :], 3, axis=0)  # 3xH x W
    return ir_tensor.astype(np.float32), ir_np.shape  # (3,H,W), (h0, w0)


def parse_args():
    ap = argparse.ArgumentParser(description="Lite-Mono RKNN inference on IR image.")
    ap.add_argument("--model", default="lite_mono_full.rknn", help="RKNN model path.")
    ap.add_argument("--onnx", default="lite_mono_full.onnx", help="ONNX path for pc-sim.")
    ap.add_argument("--ir", required=True, help="IR PNG path.")
    ap.add_argument("--out_dir", default="output/rknn_infer", help="Output directory.")
    ap.add_argument("--input_size", type=int, nargs=2, default=[384, 384], metavar=("H", "W"))
    ap.add_argument("--target", default="rk3588", help="Target platform; None for PC sim.")
    ap.add_argument("--pc-sim", action="store_true", help="Use PC simulator (build from ONNX).")
    ap.add_argument("--depth_gt", help="Optional depth GT PNG for metrics (需安装 torch)。")
    ap.add_argument("--depth_scale", type=float, default=0.001, help="GT scale (e.g., 0.001 for mm->m).")
    ap.add_argument("--invalid_depth", type=float, default=65535.0, help="Depth values >= are treated invalid.")
    ap.add_argument("--int8-input", action="store_true",
                    help="RKNN INT8 输入路径，预处理输出 uint8，不做 /255 归一化。")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.pc_sim and args.int8_input:
        print("[Warn] --pc-sim 走 ONNX 浮点路径，忽略 --int8-input；请在板端或 load_rknn 时再用 int8。")
        args.int8_input = False

    h, w = args.input_size
    ir_path = Path(args.ir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rknn = RKNN()
    if args.pc_sim:
        rknn.config(target_platform=args.target, output_optimize=False)
        assert rknn.load_onnx(args.onnx) == 0
        assert rknn.build(do_quantization=False) == 0
        assert rknn.init_runtime() == 0
    else:
        assert rknn.load_rknn(args.model) == 0
        init_ret = rknn.init_runtime(target=args.target)
        if init_ret != 0:
            rknn.release()
            raise RuntimeError("init_runtime failed; ensure board connected or use --pc-sim")

    inp, (h0, w0) = preprocess_ir(ir_path, (h, w), args.int8_input)
    if args.int8_input:
        outputs = rknn.inference(inputs=[inp[np.newaxis, ...]], data_format="nchw")
    else:
        outputs = rknn.inference(inputs=[inp[np.newaxis, ...]], data_format="nchw")
    disp = np.array(outputs[0], dtype=np.float32)  # expect 1x1xH x W
    depth = np.where(disp > 1e-6, 1.0 / disp, 0.0)

    depth_img = Image.fromarray(depth.squeeze(0).squeeze(0))
    depth_up = depth_img.resize((w0, h0), resample=Image.BILINEAR)
    depth_np = np.array(depth_up, dtype=np.float32)

    stem = ir_path.stem
    np.save(out_dir / f"{stem}_pred_depth.npy", depth_np.astype(np.float32))
    Image.fromarray(colorize_depth(depth_np)).save(out_dir / f"{stem}_pred_depth.png")
    print(f"[OK] Saved depth to {out_dir}")

    if args.depth_gt:
        if torch is None:
            print("[Warn] torch not available; skip metrics.")
        else:
            depth_gt_raw = np.array(Image.open(args.depth_gt)).astype(np.float32)
            depth_gt_raw[depth_gt_raw >= args.invalid_depth] = 0.0
            depth_gt_m = depth_gt_raw * args.depth_scale
            depth_gt_t = torch.from_numpy(depth_gt_m).unsqueeze(0).unsqueeze(0)
            depth_pred_t = torch.from_numpy(depth_np).unsqueeze(0).unsqueeze(0)
            valid_mask = torch.isfinite(depth_gt_t) & (depth_gt_t > 0)
            if valid_mask.any():
                diff = depth_pred_t - depth_gt_t
                abs_err = torch.abs(diff)
                mae = abs_err[valid_mask].mean().item()
                abs_rel = (abs_err[valid_mask] /
                           torch.clamp(depth_gt_t[valid_mask], min=1e-6)).mean().item()
                rmse = torch.sqrt((diff[valid_mask] ** 2).mean()).item()

                # compute_scale_and_shift expects (N,H,W); squeeze channel dim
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
                print(f"Scale+Shift -> AbsRel: {abs_rel_ss:.4f}  RMSE: {rmse_ss:.4f} m  MAE: {mae_ss:.4f} m")
            else:
                print("No valid depth_gt pixels; metrics skipped.")

    rknn.release()


if __name__ == "__main__":
    main()
