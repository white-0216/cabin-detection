#!/usr/bin/env python3
import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
'''

conda run -n mmdeploy310 python modules/lite-mono/example/eval_split_onnx_depth_dirs.py \
  --full-manifest modules/lite-mono/example/split_models/weights19_old/weights19_old_manifest.json \
  --no-xca-manifest modules/lite-mono/example/split_models/weights19_old/weights19_old_no_xca_manifest.json \
  --ir-dir /home/xdu/智能座舱项目/单目深度估计/Lite-Mono/extracted_batch/0205夜晚/ir \
  --depth-dir /home/xdu/智能座舱项目/单目深度估计/Lite-Mono/extracted_batch/0205夜晚/depth \
  --out-dir output/eval_full_vs_no_xca \
  --depth-scale 0.001 \
  --invalid-depth 5000 \
  --save-pred

'''


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from midas_loss import compute_scale_and_shift  # noqa: E402


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_args():
    ap = argparse.ArgumentParser(
        description="Evaluate full vs no_xca Lite-Mono split ONNX models on IR/depth directories."
    )
    ap.add_argument("--full-manifest", required=True,
                    help="Manifest JSON for the full model split export.")
    ap.add_argument("--no-xca-manifest", required=True,
                    help="Manifest JSON for the no_xca split export.")
    ap.add_argument("--ir-dir", required=True, help="Directory containing IR images.")
    ap.add_argument("--depth-dir", required=True, help="Directory containing GT depth images.")
    ap.add_argument("--out-dir", default="output/eval_split_compare",
                    help="Directory to write summaries and optional predictions.")
    ap.add_argument("--depth-scale", type=float, default=0.001,
                    help="Scale GT depth raw values to meters.")
    ap.add_argument("--invalid-depth", type=float, default=65535.0,
                    help="GT depth values >= this are treated invalid.")
    ap.add_argument("--providers", nargs="*", default=["CPUExecutionProvider"],
                    help="ONNX Runtime providers. Default: CPUExecutionProvider.")
    ap.add_argument("--max-frames", type=int, default=-1,
                    help="Maximum number of matched frames to evaluate.")
    ap.add_argument("--save-pred", action="store_true",
                    help="Save predicted depth npy/png for both models.")
    return ap.parse_args()


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def colorize_depth(depth_np):
    import matplotlib.cm as cm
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


def collect_images(path: Path):
    items = {}
    for p in sorted(path.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        items[p.stem] = p
    return items


def preprocess_ir(ir_path: Path, out_size_hw):
    ir_np = np.array(Image.open(ir_path)).astype(np.float32)
    h0, w0 = ir_np.shape[:2]
    if ir_np.ndim == 3:
        ir_np = ir_np[..., 0]
    lo, hi = np.percentile(ir_np, [2, 98])
    if hi > lo:
        ir_np = (ir_np - lo) / (hi - lo)
    else:
        ir_np = ir_np - lo
    ir_np = np.clip(ir_np, 0.0, 1.0)
    ir_resized = np.array(
        Image.fromarray((ir_np * 255).astype(np.uint8)).resize(
            (out_size_hw[1], out_size_hw[0]), resample=Image.BILINEAR
        )
    ).astype(np.float32) / 255.0
    ir_tensor = np.repeat(ir_resized[None, :, :], 3, axis=0)
    ir_tensor = ir_tensor[None, ...]
    return ir_tensor.astype(np.float32), (h0, w0)


def load_depth_gt(depth_path: Path, depth_scale: float, invalid_depth: float):
    depth_gt_raw = np.array(Image.open(depth_path)).astype(np.float32)
    if depth_gt_raw.ndim == 3:
        depth_gt_raw = depth_gt_raw[..., 0]
    depth_gt_raw[depth_gt_raw >= invalid_depth] = 0.0
    return depth_gt_raw * depth_scale


@dataclass
class MetricResult:
    raw_abs_rel: float
    raw_rmse: float
    raw_mae: float
    aligned_abs_rel: float
    aligned_rmse: float
    aligned_mae: float
    aligned_scale: float
    aligned_shift: float
    valid_pixels: int


def compute_metrics(depth_pred_np: np.ndarray, depth_gt_np: np.ndarray):
    depth_pred_t = torch.from_numpy(depth_pred_np).unsqueeze(0).unsqueeze(0)
    depth_gt_t = torch.from_numpy(depth_gt_np).unsqueeze(0).unsqueeze(0)
    valid_mask = torch.isfinite(depth_gt_t) & (depth_gt_t > 0)
    valid_pixels = int(valid_mask.sum().item())
    if valid_pixels == 0:
        return None

    diff = depth_pred_t - depth_gt_t
    abs_err = torch.abs(diff)
    raw_mae = abs_err[valid_mask].mean().item()
    raw_abs_rel = (
        abs_err[valid_mask] / torch.clamp(depth_gt_t[valid_mask], min=1e-6)
    ).mean().item()
    raw_rmse = torch.sqrt((diff[valid_mask] ** 2).mean()).item()

    depth_pred_full = depth_pred_t.squeeze(1)
    depth_gt_full = depth_gt_t.squeeze(1)
    mask_full = valid_mask.squeeze(1)
    scale, shift = compute_scale_and_shift(depth_pred_full, depth_gt_full, mask_full)
    aligned = scale.view(-1, 1, 1) * depth_pred_full + shift.view(-1, 1, 1)
    valid_aligned = mask_full & torch.isfinite(aligned)
    diff_ss = aligned - depth_gt_full
    aligned_mae = torch.abs(diff_ss)[valid_aligned].mean().item()
    aligned_abs_rel = (
        torch.abs(diff_ss)[valid_aligned] /
        torch.clamp(depth_gt_full[valid_aligned], min=1e-6)
    ).mean().item()
    aligned_rmse = torch.sqrt((diff_ss[valid_aligned] ** 2).mean()).item()

    return MetricResult(
        raw_abs_rel=raw_abs_rel,
        raw_rmse=raw_rmse,
        raw_mae=raw_mae,
        aligned_abs_rel=aligned_abs_rel,
        aligned_rmse=aligned_rmse,
        aligned_mae=aligned_mae,
        aligned_scale=float(scale.item()),
        aligned_shift=float(shift.item()),
        valid_pixels=valid_pixels,
    )


class SplitOnnxRunner:
    def __init__(self, manifest_path: Path, providers):
        self.manifest_path = manifest_path.resolve()
        self.manifest = load_json(self.manifest_path)
        prefix = self.manifest_path.stem.replace("_manifest", "")
        model_dir = self.manifest_path.parent
        self.encoder_path = model_dir / f"{prefix}_encoder.onnx"
        self.depth_path = model_dir / f"{prefix}_depth.onnx"
        self.input_h = int(self.manifest["input_shape"][2])
        self.input_w = int(self.manifest["input_shape"][3])
        self.encoder_sess = ort.InferenceSession(str(self.encoder_path), providers=providers)
        self.depth_sess = ort.InferenceSession(str(self.depth_path), providers=providers)
        self.encoder_input_name = self.encoder_sess.get_inputs()[0].name
        self.depth_input_names = [x.name for x in self.depth_sess.get_inputs()]

    def predict_depth(self, ir_path: Path):
        ir_tensor, (h0, w0) = preprocess_ir(ir_path, (self.input_h, self.input_w))
        encoder_outputs = self.encoder_sess.run(None, {self.encoder_input_name: ir_tensor})
        depth_inputs = {
            self.depth_input_names[i]: np.array(encoder_outputs[i], dtype=np.float32)
            for i in range(len(self.depth_input_names))
        }
        depth_outputs = self.depth_sess.run(None, depth_inputs)
        disp = np.array(depth_outputs[0], dtype=np.float32)
        depth = np.where(disp > 1e-6, 1.0 / disp, 0.0)
        depth_img = Image.fromarray(depth.squeeze(0).squeeze(0))
        depth_up = depth_img.resize((w0, h0), resample=Image.BILINEAR)
        depth_np = np.array(depth_up, dtype=np.float32)
        return depth_np


def summarize(rows, prefix):
    keys = [
        "raw_abs_rel", "raw_rmse", "raw_mae",
        "aligned_abs_rel", "aligned_rmse", "aligned_mae",
    ]
    summary = {"count": len(rows)}
    for key in keys:
        vals = [r[f"{prefix}_{key}"] for r in rows if np.isfinite(r[f"{prefix}_{key}"])]
        summary[key] = float(np.mean(vals)) if vals else float("nan")
    return summary


def main():
    args = parse_args()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    full_runner = SplitOnnxRunner(Path(args.full_manifest), args.providers)
    no_xca_runner = SplitOnnxRunner(Path(args.no_xca_manifest), args.providers)

    ir_map = collect_images(Path(args.ir_dir).expanduser().resolve())
    depth_map = collect_images(Path(args.depth_dir).expanduser().resolve())
    matched_stems = sorted(set(ir_map) & set(depth_map))
    if args.max_frames > 0:
        matched_stems = matched_stems[:args.max_frames]
    if not matched_stems:
        raise RuntimeError("No matched files found between ir-dir and depth-dir by stem.")

    if args.save_pred:
        for sub in [
            "full/pred_npy", "full/pred_png",
            "no_xca/pred_npy", "no_xca/pred_png",
        ]:
            (out_dir / sub).mkdir(parents=True, exist_ok=True)

    rows = []
    print(f"[match] frames={len(matched_stems)}")
    for idx, stem in enumerate(matched_stems, start=1):
        ir_path = ir_map[stem]
        depth_path = depth_map[stem]
        depth_gt_np = load_depth_gt(depth_path, args.depth_scale, args.invalid_depth)

        full_pred = full_runner.predict_depth(ir_path)
        no_xca_pred = no_xca_runner.predict_depth(ir_path)

        full_metrics = compute_metrics(full_pred, depth_gt_np)
        no_xca_metrics = compute_metrics(no_xca_pred, depth_gt_np)
        if full_metrics is None or no_xca_metrics is None:
            print(f"[{idx}/{len(matched_stems)}] {stem} skipped: no valid GT pixels")
            continue

        row = {
            "stem": stem,
            "ir_path": str(ir_path),
            "depth_path": str(depth_path),
            "full_valid_pixels": full_metrics.valid_pixels,
            "full_raw_abs_rel": full_metrics.raw_abs_rel,
            "full_raw_rmse": full_metrics.raw_rmse,
            "full_raw_mae": full_metrics.raw_mae,
            "full_aligned_abs_rel": full_metrics.aligned_abs_rel,
            "full_aligned_rmse": full_metrics.aligned_rmse,
            "full_aligned_mae": full_metrics.aligned_mae,
            "full_aligned_scale": full_metrics.aligned_scale,
            "full_aligned_shift": full_metrics.aligned_shift,
            "no_xca_valid_pixels": no_xca_metrics.valid_pixels,
            "no_xca_raw_abs_rel": no_xca_metrics.raw_abs_rel,
            "no_xca_raw_rmse": no_xca_metrics.raw_rmse,
            "no_xca_raw_mae": no_xca_metrics.raw_mae,
            "no_xca_aligned_abs_rel": no_xca_metrics.aligned_abs_rel,
            "no_xca_aligned_rmse": no_xca_metrics.aligned_rmse,
            "no_xca_aligned_mae": no_xca_metrics.aligned_mae,
            "no_xca_aligned_scale": no_xca_metrics.aligned_scale,
            "no_xca_aligned_shift": no_xca_metrics.aligned_shift,
        }
        rows.append(row)

        print(
            f"[{idx}/{len(matched_stems)}] {stem} | "
            f"full aligned AbsRel={full_metrics.aligned_abs_rel:.4f} RMSE={full_metrics.aligned_rmse:.4f} "
            f"| no_xca aligned AbsRel={no_xca_metrics.aligned_abs_rel:.4f} RMSE={no_xca_metrics.aligned_rmse:.4f}"
        )

        if args.save_pred:
            np.save(out_dir / "full/pred_npy" / f"{stem}_pred_depth.npy", full_pred.astype(np.float32))
            Image.fromarray(colorize_depth(full_pred)).save(
                out_dir / "full/pred_png" / f"{stem}_pred_depth.png"
            )
            np.save(out_dir / "no_xca/pred_npy" / f"{stem}_pred_depth.npy", no_xca_pred.astype(np.float32))
            Image.fromarray(colorize_depth(no_xca_pred)).save(
                out_dir / "no_xca/pred_png" / f"{stem}_pred_depth.png"
            )

    if not rows:
        raise RuntimeError("No frames produced valid metrics.")

    full_summary = summarize(rows, "full")
    no_xca_summary = summarize(rows, "no_xca")
    compare_summary = {
        "aligned_abs_rel_delta_no_xca_minus_full":
            no_xca_summary["aligned_abs_rel"] - full_summary["aligned_abs_rel"],
        "aligned_rmse_delta_no_xca_minus_full":
            no_xca_summary["aligned_rmse"] - full_summary["aligned_rmse"],
        "aligned_mae_delta_no_xca_minus_full":
            no_xca_summary["aligned_mae"] - full_summary["aligned_mae"],
        "raw_abs_rel_delta_no_xca_minus_full":
            no_xca_summary["raw_abs_rel"] - full_summary["raw_abs_rel"],
        "raw_rmse_delta_no_xca_minus_full":
            no_xca_summary["raw_rmse"] - full_summary["raw_rmse"],
        "raw_mae_delta_no_xca_minus_full":
            no_xca_summary["raw_mae"] - full_summary["raw_mae"],
    }

    csv_path = out_dir / "per_image_metrics.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "frames": len(rows),
        "full": full_summary,
        "no_xca": no_xca_summary,
        "compare": compare_summary,
        "full_manifest": str(Path(args.full_manifest).resolve()),
        "no_xca_manifest": str(Path(args.no_xca_manifest).resolve()),
        "ir_dir": str(Path(args.ir_dir).resolve()),
        "depth_dir": str(Path(args.depth_dir).resolve()),
    }
    json_path = out_dir / "summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n[summary] full")
    print(
        f"Raw       -> AbsRel: {full_summary['raw_abs_rel']:.4f}  "
        f"RMSE: {full_summary['raw_rmse']:.4f} m  MAE: {full_summary['raw_mae']:.4f} m"
    )
    print(
        f"ScaleShift-> AbsRel: {full_summary['aligned_abs_rel']:.4f}  "
        f"RMSE: {full_summary['aligned_rmse']:.4f} m  MAE: {full_summary['aligned_mae']:.4f} m"
    )

    print("\n[summary] no_xca")
    print(
        f"Raw       -> AbsRel: {no_xca_summary['raw_abs_rel']:.4f}  "
        f"RMSE: {no_xca_summary['raw_rmse']:.4f} m  MAE: {no_xca_summary['raw_mae']:.4f} m"
    )
    print(
        f"ScaleShift-> AbsRel: {no_xca_summary['aligned_abs_rel']:.4f}  "
        f"RMSE: {no_xca_summary['aligned_rmse']:.4f} m  MAE: {no_xca_summary['aligned_mae']:.4f} m"
    )

    print("\n[compare] no_xca - full")
    print(
        f"Raw       -> dAbsRel: {compare_summary['raw_abs_rel_delta_no_xca_minus_full']:+.4f}  "
        f"dRMSE: {compare_summary['raw_rmse_delta_no_xca_minus_full']:+.4f} m  "
        f"dMAE: {compare_summary['raw_mae_delta_no_xca_minus_full']:+.4f} m"
    )
    print(
        f"ScaleShift-> dAbsRel: {compare_summary['aligned_abs_rel_delta_no_xca_minus_full']:+.4f}  "
        f"dRMSE: {compare_summary['aligned_rmse_delta_no_xca_minus_full']:+.4f} m  "
        f"dMAE: {compare_summary['aligned_mae_delta_no_xca_minus_full']:+.4f} m"
    )
    print(f"\n[output] csv={csv_path}")
    print(f"[output] json={json_path}")


if __name__ == "__main__":
    main()
