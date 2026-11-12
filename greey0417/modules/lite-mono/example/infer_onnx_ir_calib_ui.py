#!/usr/bin/env python3
"""
Interactive Lite-Mono calibration viewer.

Recommended workflow:
  1. Use point-depth mode if you can measure camera-to-point distance.
  2. Use segment-length mode only when direct depth measurement is unavailable.

Examples:
  python modules/lite-mono/example/infer_onnx_ir_calib_ui.py \
    --onnx models/lite-mono/lite_mono_full_2.5m.onnx \
    --ir /path/to/frame.png \
    --input-size 384 384 \
    --mode point-depth \
    --save-calib modules/lite-mono/auto_calib_from_clicks.yaml

  python modules/lite-mono/example/infer_onnx_ir_calib_ui.py \
    --pred-depth-npy modules/lite-mono/example/onnx_demo/000000_ir_pred_depth.npy \
    --mode point-depth \
    --no-gui \
    --export-preview /tmp/lite_mono_calib_preview.png
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
except Exception:
    ort = None


@dataclass
class CameraParam:
    fx: float
    fy: float
    cx: float
    cy: float
    skew: float
    dist: np.ndarray
    fisheye: bool
    width: int
    height: int


@dataclass
class PointDepthSample:
    x: int
    y: int
    pred_depth_m: float
    true_depth_m: float


@dataclass
class SegmentLengthSample:
    p0: Tuple[int, int]
    p1: Tuple[int, int]
    pred_length_m: float
    true_length_m: float


def colorize_depth(depth_np: np.ndarray) -> np.ndarray:
    valid = depth_np[np.isfinite(depth_np) & (depth_np > 0)]
    if valid.size == 0:
        vmin = float(np.nanmin(depth_np)) if depth_np.size else 0.0
        vmax = float(np.nanmax(depth_np)) if depth_np.size else 1.0
    else:
        vmin = float(valid.min())
        vmax = float(np.percentile(valid, 95))
    if not np.isfinite(vmin):
        vmin = 0.0
    if not np.isfinite(vmax) or vmax <= vmin:
        vmax = vmin + 1e-6
    normed = np.clip((depth_np - vmin) / (vmax - vmin), 0.0, 1.0)
    return (cm.magma(normed)[..., :3] * 255).astype(np.uint8)


def parse_metric_value(text: str) -> float:
    s = text.strip().lower()
    if not s:
        raise ValueError("empty input")
    if s.endswith("mm"):
        return float(s[:-2].strip()) / 1000.0
    if s.endswith("cm"):
        return float(s[:-2].strip()) / 100.0
    if s.endswith("m"):
        return float(s[:-1].strip())
    value = float(s)
    return value / 1000.0 if value > 20.0 else value


def trim(text: str) -> str:
    return text.strip()


def to_lower_ascii(text: str) -> str:
    return trim(text).lower()


def read_next_value_line(lines: Sequence[str], idx: int) -> Tuple[int, Optional[str]]:
    while idx < len(lines):
        line = trim(lines[idx])
        idx += 1
        if line:
            return idx, line
    return idx, None


def parse_double_list(text: str) -> List[float]:
    parts = text.split()
    return [float(v) for v in parts]


def load_camera_param_from_text_file(path: str, profile: str) -> CameraParam:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    blocks = {
        "rgb": {"width": 0, "height": 0, "K": None, "D": None},
        "ir": {"width": 0, "height": 0, "K": None, "D": None},
    }

    current_profile = ""
    idx = 0
    while idx < len(lines):
        line = trim(lines[idx])
        idx += 1
        if not line:
            continue
        if line.startswith("#"):
            lower = to_lower_ascii(line)
            if "rgb" in lower:
                current_profile = "rgb"
            elif "ir" in lower:
                current_profile = "ir"
            continue
        if not current_profile:
            continue
        block = blocks[current_profile]
        lower = to_lower_ascii(line)
        if lower == "width":
            idx, value = read_next_value_line(lines, idx)
            if value is None:
                raise ValueError(f"failed to parse width for profile {current_profile}")
            block["width"] = int(value)
        elif lower == "height":
            idx, value = read_next_value_line(lines, idx)
            if value is None:
                raise ValueError(f"failed to parse height for profile {current_profile}")
            block["height"] = int(value)
        elif lower == "camera matrix":
            rows = []
            for _ in range(3):
                idx, value = read_next_value_line(lines, idx)
                if value is None:
                    raise ValueError(f"failed to parse camera matrix for profile {current_profile}")
                vals = parse_double_list(value)
                if len(vals) != 3:
                    raise ValueError(f"camera matrix row must have 3 values for profile {current_profile}")
                rows.append(vals)
            block["K"] = np.asarray(rows, dtype=np.float64)
        elif lower == "distortion":
            idx, value = read_next_value_line(lines, idx)
            if value is None:
                raise ValueError(f"failed to parse distortion for profile {current_profile}")
            vals = parse_double_list(value)
            if len(vals) != 4:
                raise ValueError(f"fisheye distortion must have 4 values for profile {current_profile}")
            block["D"] = np.asarray(vals, dtype=np.float64)

    key = to_lower_ascii(profile)
    if key not in blocks:
        raise ValueError("camera param profile must be rgb or ir")
    block = blocks[key]
    if block["K"] is None or block["D"] is None or block["width"] <= 0 or block["height"] <= 0:
        raise ValueError(f"profile {key} is missing width/height/matrix/distortion")
    K = block["K"]
    return CameraParam(
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
        skew=float(K[0, 1]),
        dist=np.asarray(block["D"], dtype=np.float64).reshape(4, 1),
        fisheye=True,
        width=int(block["width"]),
        height=int(block["height"]),
    )


def camera_matrix(cam: CameraParam) -> np.ndarray:
    return np.array(
        [[cam.fx, cam.skew, cam.cx],
         [0.0, cam.fy, cam.cy],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def undistort_pixels_to_normalized(points_xy: Sequence[Tuple[int, int]], cam: CameraParam) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 1, 2)
    K = camera_matrix(cam)
    if cam.fisheye:
        und = cv2.fisheye.undistortPoints(pts, K, cam.dist)
    else:
        und = cv2.undistortPoints(pts, K, cam.dist)
    return und.reshape(-1, 2)


def preprocess_ir(ir_path: Path, out_size_hw: Tuple[int, int]) -> Tuple[np.ndarray, Tuple[int, int], np.ndarray]:
    ir_np = np.array(Image.open(ir_path))
    if ir_np.ndim == 3:
        ir_gray = cv2.cvtColor(ir_np, cv2.COLOR_RGB2GRAY)
    else:
        ir_gray = ir_np
    ir_gray = ir_gray.astype(np.float32)
    h0, w0 = ir_gray.shape
    lo, hi = np.percentile(ir_gray, [2, 98])
    if hi > lo:
        ir_norm = (ir_gray - lo) / (hi - lo)
    else:
        ir_norm = ir_gray - lo
    ir_norm = np.clip(ir_norm, 0.0, 1.0)
    resized = np.array(
        Image.fromarray((ir_norm * 255).astype(np.uint8)).resize(
            (out_size_hw[1], out_size_hw[0]), resample=Image.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0
    ir_tensor = np.repeat(resized[None, :, :], 3, axis=0)[None, ...].astype(np.float32)
    return ir_tensor, (h0, w0), ir_norm


def create_onnx_session(onnx_path: str):
    if ort is None:
        raise RuntimeError("onnxruntime is not installed; use --pred-depth-npy or install onnxruntime")
    return ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])


def run_onnx_depth_with_session(session, ir_path: str, input_size_hw: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    ir_tensor, (h0, w0), ir_norm = preprocess_ir(Path(ir_path), input_size_hw)
    outputs = session.run(None, {session.get_inputs()[0].name: ir_tensor})
    disp = np.asarray(outputs[0], dtype=np.float32)
    depth = np.where(disp > 1e-6, 1.0 / disp, 0.0)
    depth_img = Image.fromarray(depth.squeeze(0).squeeze(0))
    depth_up = depth_img.resize((w0, h0), resample=Image.BILINEAR)
    return np.asarray(depth_up, dtype=np.float32), ir_norm


def run_onnx_depth(onnx_path: str, ir_path: str, input_size_hw: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    session = create_onnx_session(onnx_path)
    return run_onnx_depth_with_session(session, ir_path, input_size_hw)


def load_ir_for_display(ir_path: Optional[str]) -> Optional[np.ndarray]:
    if not ir_path:
        return None
    ir_np = np.array(Image.open(ir_path))
    if ir_np.ndim == 2:
        return ir_np
    return cv2.cvtColor(ir_np, cv2.COLOR_RGB2GRAY)


def normalize_gray_for_display(gray: np.ndarray) -> np.ndarray:
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    gray_f = gray.astype(np.float32)
    lo = float(np.percentile(gray_f, 2))
    hi = float(np.percentile(gray_f, 98))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + 1e-6:
        lo = float(np.min(gray_f)) if gray_f.size else 0.0
        hi = float(np.max(gray_f)) if gray_f.size else 1.0
    if hi <= lo + 1e-6:
        hi = lo + 1.0
    disp = np.clip((gray_f - lo) / (hi - lo), 0.0, 1.0)
    return (disp * 255.0).astype(np.uint8)


def list_image_files(dir_path: str) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    files = [p for p in Path(dir_path).iterdir() if p.is_file() and p.suffix.lower() in exts]
    files.sort()
    return files


def list_npy_files(dir_path: str) -> List[Path]:
    files = [p for p in Path(dir_path).iterdir() if p.is_file() and p.suffix.lower() == ".npy"]
    files.sort()
    return files


def save_mono_calib(path: str, scale: float, shift: float) -> None:
    text = "%YAML:1.0\n---\nscale: {:.16e}\nshift: {:.16e}\n".format(scale, shift)
    Path(path).write_text(text, encoding="utf-8")


def solve_point_depth(samples: Sequence[PointDepthSample], assume_zero_shift: bool) -> Optional[Tuple[float, float, float]]:
    if not samples:
        return None
    pred = np.asarray([s.pred_depth_m for s in samples], dtype=np.float64)
    true = np.asarray([s.true_depth_m for s in samples], dtype=np.float64)
    if assume_zero_shift or len(samples) == 1:
        denom = float(np.dot(pred, pred))
        if denom <= 1e-12:
            return None
        scale = float(np.dot(pred, true) / denom)
        shift = 0.0
        resid = true - scale * pred
    else:
        A = np.stack([pred, np.ones_like(pred)], axis=1)
        params, _, _, _ = np.linalg.lstsq(A, true, rcond=None)
        scale = float(params[0])
        shift = float(params[1])
        resid = true - (scale * pred + shift)
    rmse = float(np.sqrt(np.mean(np.square(resid)))) if resid.size else 0.0
    return scale, shift, rmse


def raw_segment_length_m(depth_np: np.ndarray,
                         p0: Tuple[int, int],
                         p1: Tuple[int, int],
                         cam: CameraParam) -> Optional[float]:
    h, w = depth_np.shape[:2]
    x0, y0 = p0
    x1, y1 = p1
    if min(x0, y0, x1, y1) < 0 or x0 >= w or x1 >= w or y0 >= h or y1 >= h:
        return None
    d0 = float(depth_np[y0, x0])
    d1 = float(depth_np[y1, x1])
    if not np.isfinite(d0) or not np.isfinite(d1) or d0 <= 1e-6 or d1 <= 1e-6:
        return None
    rays = undistort_pixels_to_normalized([p0, p1], cam)
    p3d_0 = np.array([rays[0, 0] * d0, rays[0, 1] * d0, d0], dtype=np.float64)
    p3d_1 = np.array([rays[1, 0] * d1, rays[1, 1] * d1, d1], dtype=np.float64)
    return float(np.linalg.norm(p3d_0 - p3d_1))


def solve_segment_scale(samples: Sequence[SegmentLengthSample]) -> Optional[Tuple[float, float]]:
    if not samples:
        return None
    pred = np.asarray([s.pred_length_m for s in samples], dtype=np.float64)
    true = np.asarray([s.true_length_m for s in samples], dtype=np.float64)
    denom = float(np.dot(pred, pred))
    if denom <= 1e-12:
        return None
    scale = float(np.dot(pred, true) / denom)
    resid = true - scale * pred
    rmse = float(np.sqrt(np.mean(np.square(resid)))) if resid.size else 0.0
    return scale, rmse


def make_status_text(mode: str,
                     point_samples: Sequence[PointDepthSample],
                     segment_samples: Sequence[SegmentLengthSample],
                     assume_zero_shift: bool,
                     point_solution: Optional[Tuple[float, float, float]],
                     segment_solution: Optional[Tuple[float, float]]) -> str:
    lines = [
        f"mode={mode}",
        "point-depth is recommended when direct distance-to-camera can be measured",
        "keys: q quit, u undo last sample, w save calib yaml",
    ]
    if mode == "point-depth":
        lines.append(f"samples={len(point_samples)} assume_zero_shift={int(assume_zero_shift)}")
        if point_solution is None:
            need = 1 if assume_zero_shift else 2
            lines.append(f"click points and type true depth, need >= {need} sample(s)")
        else:
            scale, shift, rmse = point_solution
            lines.append(f"scale={scale:.6f} shift={shift:.6f} rmse={rmse:.4f} m")
    else:
        lines.append(f"samples={len(segment_samples)} shift=0 fixed")
        lines.append("segment-length only solves scale reliably")
        if segment_solution is None:
            lines.append("click two endpoints then type the true segment length")
        else:
            scale, rmse = segment_solution
            lines.append(f"scale={scale:.6f} shift=0 rmse={rmse:.4f} m")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Interactive Lite-Mono calibration helper.")
    ap.add_argument("--onnx", help="ONNX Lite-Mono model path.")
    ap.add_argument("--ir", help="IR image path for inference/display.")
    ap.add_argument("--ir-dir", help="IR image directory for realtime/stream calibration.")
    ap.add_argument("--pred-depth-npy", help="Use a precomputed raw depth .npy instead of running ONNX.")
    ap.add_argument("--pred-depth-dir", help="Use precomputed raw depth .npy directory aligned with --ir-dir.")
    ap.add_argument("--input-size", type=int, nargs=2, metavar=("H", "W"),
                    help="Model input size for --onnx.")
    ap.add_argument("--mode", choices=["point-depth", "segment-length"], default="point-depth")
    ap.add_argument("--camera-param-file", help="cam_param.txt-style file, required for segment-length.")
    ap.add_argument("--camera-param-profile", default="ir", choices=["rgb", "ir"])
    ap.add_argument("--assume-zero-shift", action="store_true",
                    help="Force shift=0. Recommended for segment-length and single depth points.")
    ap.add_argument("--save-calib", help="YAML output path, can also be written by pressing w.")
    ap.add_argument("--export-preview", help="Save current figure preview to this image path.")
    ap.add_argument("--fps", type=float, default=5.0, help="Realtime playback fps for --ir-dir.")
    ap.add_argument("--no-gui", action="store_true", help="Do not block on GUI; useful for smoke tests.")
    return ap.parse_args()


def run_live_stream(args: argparse.Namespace) -> int:
    if args.no_gui:
        print("--ir-dir realtime mode requires GUI; remove --no-gui", file=sys.stderr)
        return 2
    if args.mode == "segment-length" and not args.camera_param_file:
        print("--mode segment-length requires --camera-param-file", file=sys.stderr)
        return 2
    if not args.pred_depth_dir and (not args.onnx or not args.input_size):
        print("--ir-dir requires either --pred-depth-dir or (--onnx and --input-size H W)", file=sys.stderr)
        return 2

    ir_files = list_image_files(args.ir_dir)
    if not ir_files:
        print(f"no IR images found in {args.ir_dir}", file=sys.stderr)
        return 2

    depth_files = None
    if args.pred_depth_dir:
        depth_files = list_npy_files(args.pred_depth_dir)
        if len(depth_files) != len(ir_files):
            print("--pred-depth-dir file count must match --ir-dir", file=sys.stderr)
            return 2

    session = None
    if depth_files is None:
        session = create_onnx_session(args.onnx)

    cam = None
    if args.camera_param_file:
        cam = load_camera_param_from_text_file(args.camera_param_file, args.camera_param_profile)
        print("[camera]", args.camera_param_profile,
              f"fx={cam.fx:.3f} fy={cam.fy:.3f} cx={cam.cx:.3f} cy={cam.cy:.3f} fisheye={int(cam.fisheye)}")

    point_samples: List[PointDepthSample] = []
    segment_samples: List[SegmentLengthSample] = []
    pending_segment_points: List[Tuple[int, int]] = []

    state = {
        "frame_idx": 0,
        "paused": False,
        "current_ir_u8": None,
        "current_depth": None,
        "current_frame_name": "",
        "current_solution": None,
        "last_point": None,
    }

    def current_solution_text() -> str:
        point_solution = solve_point_depth(point_samples, args.assume_zero_shift)
        segment_solution = solve_segment_scale(segment_samples)
        if args.mode == "point-depth":
            state["current_solution"] = point_solution
            if point_solution is None:
                need = 1 if args.assume_zero_shift else 2
                return f"point-depth samples={len(point_samples)} need>={need}"
            scale, shift, rmse = point_solution
            return f"point-depth samples={len(point_samples)} scale={scale:.4f} shift={shift:.4f} rmse={rmse:.4f}m"
        state["current_solution"] = segment_solution
        if segment_solution is None:
            return f"segment-length samples={len(segment_samples)} shift=0"
        scale, rmse = segment_solution
        return f"segment-length samples={len(segment_samples)} scale={scale:.4f} shift=0 rmse={rmse:.4f}m"

    def save_current_solution() -> None:
        solution = state["current_solution"]
        if solution is None:
            print("[save] no solution yet")
            return
        out_path = args.save_calib or "modules/lite-mono/auto_calib_from_clicks.yaml"
        if args.mode == "point-depth":
            scale, shift, _ = solution
        else:
            scale, _ = solution
            shift = 0.0
        save_mono_calib(out_path, float(scale), float(shift))
        print(f"[save] wrote {out_path} scale={scale:.6f} shift={shift:.6f}")

    def load_frame(index: int) -> None:
        ir_path = ir_files[index]
        ir_display = load_ir_for_display(str(ir_path))
        if ir_display is None:
            raise RuntimeError(f"failed to load {ir_path}")
        ir_u8 = normalize_gray_for_display(ir_display)
        if depth_files is not None:
            depth_np = np.load(depth_files[index]).astype(np.float32)
        else:
            depth_np, _ = run_onnx_depth_with_session(session, str(ir_path), tuple(args.input_size))
        state["current_ir_u8"] = ir_u8
        state["current_depth"] = depth_np
        state["current_frame_name"] = ir_path.name
        state["last_point"] = None

    def render_canvas() -> np.ndarray:
        ir_u8 = state["current_ir_u8"]
        depth_np = state["current_depth"]
        left = cv2.cvtColor(ir_u8, cv2.COLOR_GRAY2BGR)
        right = cv2.cvtColor(colorize_depth(depth_np), cv2.COLOR_RGB2BGR)
        canvas = np.hstack([left, right])
        h, w = left.shape[:2]
        cv2.putText(canvas, f"IR  {state['current_frame_name']}", (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Pred Depth", (w + 12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        status = current_solution_text()
        cv2.putText(canvas, status, (12, h - 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
        help_text = "left click: add sample | space: pause | n: next | u: undo | s: save | q: quit"
        cv2.putText(canvas, help_text, (12, h - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 180), 1, cv2.LINE_AA)
        if state["paused"]:
            cv2.putText(canvas, "PAUSED", (w - 40, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)
        if state["last_point"] is not None:
            px, py = state["last_point"]
            cv2.circle(canvas, (px, py), 5, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.circle(canvas, (px + w, py), 5, (255, 255, 0), 2, cv2.LINE_AA)
        return canvas

    def on_click(event, x, y, flags, userdata) -> None:
        del event, flags, userdata
        if state["current_depth"] is None:
            return
        ir_u8 = state["current_ir_u8"]
        depth_np = state["current_depth"]
        h, w = ir_u8.shape[:2]
        if y < 0 or y >= h:
            return
        if x < 0 or x >= 2 * w:
            return
        px = x if x < w else x - w
        py = y
        pred_depth_m = float(depth_np[py, px])
        if not np.isfinite(pred_depth_m) or pred_depth_m <= 1e-6:
            print(f"[click] invalid predicted depth at ({px},{py})")
            return

        state["paused"] = True
        state["last_point"] = (px, py)

        if args.mode == "point-depth":
            try:
                answer = input(
                    f"[point-depth] frame={state['current_frame_name']} pixel=({px},{py}) "
                    f"pred={pred_depth_m:.4f} m, input true camera-to-point depth [m/cm/mm]: "
                )
                true_depth_m = parse_metric_value(answer)
            except Exception as exc:
                print(f"[point-depth] ignored: {exc}")
                return
            point_samples.append(PointDepthSample(px, py, pred_depth_m, true_depth_m))
            print(f"[point-depth] add frame={state['current_frame_name']} pixel=({px},{py}) "
                  f"pred={pred_depth_m:.4f}m true={true_depth_m:.4f}m")
            return

        pending_segment_points.append((px, py))
        if len(pending_segment_points) < 2:
            print(f"[segment-length] first point frame={state['current_frame_name']} pixel=({px},{py})")
            return
        p0, p1 = pending_segment_points[:2]
        pending_segment_points.clear()
        pred_len_m = raw_segment_length_m(depth_np, p0, p1, cam)
        if pred_len_m is None or pred_len_m <= 1e-6:
            print(f"[segment-length] invalid segment for {p0} -> {p1}")
            return
        try:
            answer = input(
                f"[segment-length] frame={state['current_frame_name']} p0={p0} p1={p1} "
                f"raw_pred={pred_len_m:.4f} m, input true distance [m/cm/mm]: "
            )
            true_len_m = parse_metric_value(answer)
        except Exception as exc:
            print(f"[segment-length] ignored: {exc}")
            return
        segment_samples.append(SegmentLengthSample(p0, p1, pred_len_m, true_len_m))
        print(f"[segment-length] add frame={state['current_frame_name']} p0={p0} p1={p1} "
              f"raw_pred={pred_len_m:.4f}m true={true_len_m:.4f}m")

    load_frame(0)

    win_name = "lite_mono_calib_live"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, on_click)

    print("[guide] realtime point-depth mode: click one point, then type the real camera-to-point distance.")
    print("[guide] one point gives scale with shift=0; two or more points let the script fit scale+shift.")

    delay_ms = max(1, int(round(1000.0 / max(args.fps, 0.1))))
    while True:
        canvas = render_canvas()
        cv2.imshow(win_name, canvas)
        key = cv2.waitKey(delay_ms if not state["paused"] else 50) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            state["paused"] = not state["paused"]
        elif key == ord("n"):
            state["paused"] = True
            state["frame_idx"] = (state["frame_idx"] + 1) % len(ir_files)
            load_frame(state["frame_idx"])
        elif key == ord("u"):
            if args.mode == "point-depth" and point_samples:
                point_samples.pop()
                print("[undo] removed last point-depth sample")
            elif args.mode == "segment-length" and segment_samples:
                segment_samples.pop()
                print("[undo] removed last segment sample")
        elif key == ord("s"):
            save_current_solution()

        if not state["paused"]:
            state["frame_idx"] = (state["frame_idx"] + 1) % len(ir_files)
            load_frame(state["frame_idx"])

    cv2.destroyWindow(win_name)
    return 0


def main() -> int:
    args = parse_args()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

    if args.ir_dir:
        return run_live_stream(args)

    if not args.pred_depth_npy and not args.onnx:
        print("either --onnx or --pred-depth-npy is required", file=sys.stderr)
        return 2
    if args.onnx and not args.ir:
        print("--onnx requires --ir", file=sys.stderr)
        return 2
    if args.onnx and not args.input_size:
        print("--onnx requires --input-size H W", file=sys.stderr)
        return 2
    if args.mode == "segment-length" and not args.camera_param_file:
        print("--mode segment-length requires --camera-param-file", file=sys.stderr)
        return 2

    ir_display = load_ir_for_display(args.ir)
    if args.pred_depth_npy:
        depth_np = np.load(args.pred_depth_npy).astype(np.float32)
        if ir_display is None:
            ir_display = colorize_depth(depth_np)
    else:
        depth_np, ir_norm = run_onnx_depth(args.onnx, args.ir, tuple(args.input_size))
        if ir_display is None:
            ir_display = (ir_norm * 255.0).astype(np.uint8)

    cam = None
    if args.camera_param_file:
        cam = load_camera_param_from_text_file(args.camera_param_file, args.camera_param_profile)
        print("[camera]", args.camera_param_profile,
              f"fx={cam.fx:.3f} fy={cam.fy:.3f} cx={cam.cx:.3f} cy={cam.cy:.3f} fisheye={int(cam.fisheye)}")

    point_samples: List[PointDepthSample] = []
    segment_samples: List[SegmentLengthSample] = []
    pending_segment_points: List[Tuple[int, int]] = []

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ax_ir, ax_depth = axes
    ax_ir.set_title("IR")
    ax_depth.set_title("Pred Depth")
    if ir_display.ndim == 2:
        ax_ir.imshow(ir_display, cmap="gray")
    else:
        ax_ir.imshow(ir_display)
    ax_depth.imshow(colorize_depth(depth_np))
    for ax in axes:
        ax.set_axis_off()

    status_text = fig.text(0.02, 0.02, "", fontsize=10, family="monospace", va="bottom")

    state = {
        "last_solution": None,
    }

    def refresh_status() -> None:
        point_solution = solve_point_depth(point_samples, args.assume_zero_shift)
        segment_solution = solve_segment_scale(segment_samples)
        state["last_solution"] = point_solution if args.mode == "point-depth" else segment_solution
        status_text.set_text(
            make_status_text(
                args.mode,
                point_samples,
                segment_samples,
                args.assume_zero_shift,
                point_solution,
                segment_solution,
            )
        )
        fig.canvas.draw_idle()

    def save_current_solution() -> None:
        solution = state["last_solution"]
        if solution is None:
            print("[save] no solution yet")
            return
        out_path = args.save_calib or "modules/lite-mono/auto_calib_from_clicks.yaml"
        if args.mode == "point-depth":
            scale, shift, _ = solution
        else:
            scale, _ = solution
            shift = 0.0
        save_mono_calib(out_path, float(scale), float(shift))
        print(f"[save] wrote {out_path} scale={scale:.6f} shift={shift:.6f}")

    def plot_point(ax, x: int, y: int, color: str) -> None:
        ax.plot([x], [y], marker="o", markersize=6, color=color)

    def plot_segment(p0: Tuple[int, int], p1: Tuple[int, int], color: str) -> None:
        for ax in axes:
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], "-", color=color, linewidth=1.5)
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], "o", color=color, markersize=5)

    def on_click(event) -> None:
        if event.inaxes not in axes or event.xdata is None or event.ydata is None:
            return
        x = int(round(event.xdata))
        y = int(round(event.ydata))
        h, w = depth_np.shape[:2]
        if x < 0 or y < 0 or x >= w or y >= h:
            return
        pred_depth_m = float(depth_np[y, x])
        if not np.isfinite(pred_depth_m) or pred_depth_m <= 1e-6:
            print(f"[click] invalid predicted depth at ({x},{y})")
            return

        if args.mode == "point-depth":
            try:
                answer = input(
                    f"[point-depth] pixel=({x},{y}) pred={pred_depth_m:.4f} m, "
                    "input true camera-to-point depth [m/cm/mm]: "
                )
                true_depth_m = parse_metric_value(answer)
            except Exception as exc:
                print(f"[point-depth] ignored: {exc}")
                return
            point_samples.append(PointDepthSample(x, y, pred_depth_m, true_depth_m))
            for ax in axes:
                plot_point(ax, x, y, "cyan")
            print(
                f"[point-depth] add pixel=({x},{y}) pred={pred_depth_m:.4f}m true={true_depth_m:.4f}m"
            )
        else:
            pending_segment_points.append((x, y))
            for ax in axes:
                plot_point(ax, x, y, "yellow")
            if len(pending_segment_points) < 2:
                refresh_status()
                return
            p0, p1 = pending_segment_points[:2]
            pending_segment_points.clear()
            pred_len_m = raw_segment_length_m(depth_np, p0, p1, cam)
            if pred_len_m is None or pred_len_m <= 1e-6:
                print(f"[segment-length] invalid segment for {p0} -> {p1}")
                refresh_status()
                return
            try:
                answer = input(
                    f"[segment-length] p0={p0} p1={p1} raw_pred={pred_len_m:.4f} m, "
                    "input true distance [m/cm/mm]: "
                )
                true_len_m = parse_metric_value(answer)
            except Exception as exc:
                print(f"[segment-length] ignored: {exc}")
                refresh_status()
                return
            segment_samples.append(SegmentLengthSample(p0, p1, pred_len_m, true_len_m))
            plot_segment(p0, p1, "lime")
            print(
                f"[segment-length] add p0={p0} p1={p1} raw_pred={pred_len_m:.4f}m true={true_len_m:.4f}m"
            )

        refresh_status()

    def on_key(event) -> None:
        if event.key == "q":
            plt.close(fig)
            return
        if event.key == "u":
            if args.mode == "point-depth" and point_samples:
                point_samples.pop()
                print("[undo] removed last point-depth sample; reopen to clear old markers")
            elif args.mode == "segment-length" and segment_samples:
                segment_samples.pop()
                print("[undo] removed last segment sample; reopen to clear old markers")
            refresh_status()
            return
        if event.key == "w":
            save_current_solution()
            return

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    refresh_status()
    print(
        "[guide] point-depth is recommended. "
        "Use at least two depths to solve scale+shift, or one depth with --assume-zero-shift."
    )
    print(
        "[guide] segment-length only solves scale robustly; it is a fallback when direct depth measurement is hard."
    )

    if args.export_preview:
        Path(args.export_preview).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.export_preview, dpi=150, bbox_inches="tight")
        print(f"[preview] wrote {args.export_preview}")

    if args.no_gui:
        plt.close(fig)
        return 0

    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
