#!/usr/bin/env python3
import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from train_upper_body_height_model import UPPER_BODY_EDGE_SPECS


JOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (3, 5), (4, 6), (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]

STRING_COLS = {"session_id", "subject_id", "posture", "height_best_src", "depth_path", "kps2d_path"}
ANCHOR_JOINTS = [5, 6, 11, 12]
JOINT_PROCESS_ORDER = [
    ANCHOR_JOINTS,
    [3, 4, 7, 8, 13, 14],
    [1, 2, 9, 10, 15, 16, 0],
]
PARENT_JOINT = {
    0: 5,
    1: 3,
    2: 4,
    3: 5,
    4: 6,
    7: 5,
    8: 6,
    9: 7,
    10: 8,
    13: 11,
    14: 12,
    15: 13,
    16: 14,
}
PAIR_JOINT = {
    1: 2,
    2: 1,
    3: 4,
    4: 3,
    5: 6,
    6: 5,
    7: 8,
    8: 7,
    9: 10,
    10: 9,
    11: 12,
    12: 11,
    13: 14,
    14: 13,
    15: 16,
    16: 15,
}
JOINT_PRIOR_WINDOW_MM = {
    0: 360.0,
    1: 320.0,
    2: 320.0,
    3: 320.0,
    4: 320.0,
    5: 450.0,
    6: 450.0,
    7: 420.0,
    8: 420.0,
    9: 520.0,
    10: 520.0,
    11: 450.0,
    12: 450.0,
    13: 520.0,
    14: 520.0,
    15: 650.0,
    16: 650.0,
}

UPPER_BODY_PLAUSIBLE_LIMITS_MM = {
    "edge_3_5": (120.0, 450.0),
    "edge_4_6": (120.0, 450.0),
    "edge_5_6": (150.0, 700.0),
    "edge_5_7": (120.0, 450.0),
    "edge_6_8": (120.0, 450.0),
    "edge_7_9": (80.0, 500.0),
    "edge_8_10": (80.0, 500.0),
    "edge_5_11": (250.0, 900.0),
    "edge_6_12": (250.0, 900.0),
    "edge_11_12": (120.0, 500.0),
}

CAMERA_DEFAULTS = {
    "fx": 505.163,
    "fy": 505.077,
    "cx": 520.519,
    "cy": 521.047,
    "k1": 19.5157,
    "k2": 12.6314,
    "k3": 0.619415,
    "k4": 19.7907,
    "k5": 19.2669,
    "k6": 3.34924,
    "p1": 7.62024e-05,
    "p2": 7.50787e-06,
    "depth_scale": 1.0,
    "aligned_width": 1024,
    "aligned_height": 1024,
}


@dataclass
class JointEstimate:
    joint_idx: int
    joint_name: str
    x_px: float
    y_px: float
    undist_x_px: float
    undist_y_px: float
    depth_mm: float | None
    x_mm: float | None
    y_mm: float | None
    z_mm: float | None
    body_ref_depth_mm: float | None
    joint_ref_depth_mm: float | None
    candidate_count: int
    selected_candidate_count: int
    depth_spread_mm: float | None
    strategy: str
    quality_score: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recompute unsmoothed 3D joints and edge distances from saved kps2d csv + depth png artifacts. "
            "Original frame_samples edge_*_meas_mm values are preserved in orig_* columns."
        )
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to frame_samples.csv or a session directory containing frame_samples.csv",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Optional explicit root containing depth_input_u16/ and kps2d/",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory, default: <artifact_root or csv_dir>/recomputed_3d",
    )
    parser.add_argument(
        "--depth-radius",
        type=int,
        default=3,
        help="Sampling radius around each undistorted keypoint in depth pixels",
    )
    parser.add_argument(
        "--body-window-mm",
        type=float,
        default=450.0,
        help="Fallback depth prior window around the torso/body median depth",
    )
    parser.add_argument(
        "--min-prior-candidates",
        type=int,
        default=3,
        help="Minimum candidates required inside the prior window before accepting a joint depth",
    )
    parser.add_argument(
        "--aligned-size",
        type=str,
        default="1024x1024",
        help="Reference aligned color/depth size used by camera intrinsics, e.g. 1024x1024",
    )
    parser.add_argument(
        "--depth-scale",
        type=float,
        default=1.0,
        help="Depth scale in mm per raw depth unit",
    )
    return parser.parse_args()


def parse_size(text: str) -> tuple[int, int]:
    tokens = text.lower().replace("*", "x").split("x")
    if len(tokens) != 2:
        raise ValueError(f"invalid size: {text}")
    width = int(tokens[0])
    height = int(tokens[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid size: {text}")
    return width, height


def resolve_input_csv(input_path: Path) -> Path:
    if input_path.is_dir():
        for name in ("frame_samples.csv", "frame_samples_shoulder_filtered.csv"):
            candidate = input_path / name
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"no frame_samples csv found under {input_path}")
    return input_path


def resolve_optional_path(csv_dir: Path, raw_value) -> Path | None:
    if not isinstance(raw_value, str):
        return None
    value = raw_value.strip()
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = csv_dir / path
    return path


def infer_artifact_root(csv_path: Path, explicit_root: Path | None) -> Path | None:
    candidates = []
    if explicit_root is not None:
        candidates.append(explicit_root)
    parent_dir = csv_path.parent
    sibling_depth_dir = parent_dir.parent / f"{parent_dir.name}-depth"
    candidates.append(sibling_depth_dir)
    if parent_dir.name.endswith("-depth"):
        candidates.append(parent_dir)

    for candidate in candidates:
        if candidate is None:
            continue
        if (candidate / "depth_input_u16").exists() and (candidate / "kps2d").exists():
            return candidate
    return None


def build_artifact_stem(row: pd.Series) -> str | None:
    try:
        subject_id = str(row["subject_id"])
        posture = str(row["posture"])
        frame_idx = int(row["frame_idx"])
        timestamp_ms = int(row["timestamp_ms"])
    except Exception:
        return None
    return f"{subject_id}_{posture}_f{frame_idx:06d}_t{timestamp_ms}"


def resolve_artifact_files(row: pd.Series, artifact_root: Path | None) -> tuple[Path | None, Path | None]:
    depth_file = row.get("depth_file")
    kps2d_file = row.get("kps2d_file")
    depth_ok = isinstance(depth_file, Path) and depth_file.exists()
    kps2d_ok = isinstance(kps2d_file, Path) and kps2d_file.exists()
    if depth_ok and kps2d_ok:
        return depth_file, kps2d_file

    if artifact_root is None:
        return None, None

    stem = build_artifact_stem(row)
    if not stem:
        return None, None

    depth_candidate = artifact_root / "depth_input_u16" / f"{stem}_depth.png"
    kps2d_candidate = artifact_root / "kps2d" / f"{stem}_kps2d.csv"
    if depth_candidate.exists() and kps2d_candidate.exists():
        return depth_candidate, kps2d_candidate
    return None, None


def load_frame_csv(csv_path: Path, artifact_root: Path | None) -> tuple[pd.DataFrame, Path | None]:
    df = pd.read_csv(csv_path)
    for col in df.columns:
        if col not in STRING_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    csv_dir = csv_path.parent
    if "depth_path" in df.columns:
        df["depth_file"] = df["depth_path"].apply(lambda v: resolve_optional_path(csv_dir, v))
    else:
        df["depth_file"] = None
    if "kps2d_path" in df.columns:
        df["kps2d_file"] = df["kps2d_path"].apply(lambda v: resolve_optional_path(csv_dir, v))
    else:
        df["kps2d_file"] = None

    inferred_artifact_root = infer_artifact_root(csv_path, artifact_root)
    resolved_pairs = [resolve_artifact_files(row, inferred_artifact_root) for _, row in df.iterrows()]
    df["depth_file"] = [pair[0] for pair in resolved_pairs]
    df["kps2d_file"] = [pair[1] for pair in resolved_pairs]
    df["has_artifacts"] = [
        isinstance(depth_file, Path) and depth_file.exists() and isinstance(kps2d_file, Path) and kps2d_file.exists()
        for depth_file, kps2d_file in zip(df["depth_file"], df["kps2d_file"])
    ]
    return df, inferred_artifact_root


def load_kps2d_csv(kps2d_path: Path) -> pd.DataFrame:
    kps_df = pd.read_csv(kps2d_path)
    for col in ["joint_idx", "x", "y", "valid"]:
        if col in kps_df.columns:
            kps_df[col] = pd.to_numeric(kps_df[col], errors="coerce")
    return kps_df


def build_camera_params(depth_shape: tuple[int, int], aligned_size: tuple[int, int], depth_scale: float) -> dict[str, float]:
    height, width = depth_shape[:2]
    aligned_width, aligned_height = aligned_size
    sx = width / aligned_width
    sy = height / aligned_height
    params = CAMERA_DEFAULTS.copy()
    params["fx"] *= sx
    params["fy"] *= sy
    params["cx"] *= sx
    params["cy"] *= sy
    params["depth_scale"] = depth_scale
    params["aligned_width"] = width
    params["aligned_height"] = height
    return params


def build_camera_mats(cam: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    k = np.array(
        [
            [cam["fx"], 0.0, cam["cx"]],
            [0.0, cam["fy"], cam["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist = np.array(
        [[cam["k1"], cam["k2"], cam["p1"], cam["p2"], cam["k3"], cam["k4"], cam["k5"], cam["k6"]]],
        dtype=np.float64,
    )
    return k, dist


def undistort_point(point_xy: tuple[float, float], k: np.ndarray, dist: np.ndarray) -> tuple[float, float]:
    src = np.array([[point_xy]], dtype=np.float32)
    dst = cv2.undistortPoints(src, k, dist, P=k)
    return float(dst[0, 0, 0]), float(dst[0, 0, 1])


def collect_depth_samples(depth_u16: np.ndarray, x: float, y: float, radius: int, depth_scale: float) -> list[dict[str, float]]:
    xi = int(round(x))
    yi = int(round(y))
    if xi < 0 or yi < 0 or xi >= depth_u16.shape[1] or yi >= depth_u16.shape[0]:
        return []

    samples = []
    for dy in range(-radius, radius + 1):
        yy = yi + dy
        if yy < 0 or yy >= depth_u16.shape[0]:
            continue
        row = depth_u16[yy]
        for dx in range(-radius, radius + 1):
            xx = xi + dx
            if xx < 0 or xx >= depth_u16.shape[1]:
                continue
            d_raw = int(row[xx])
            if d_raw == 0:
                continue
            samples.append(
                {
                    "x": float(xx),
                    "y": float(yy),
                    "dx": float(dx),
                    "dy": float(dy),
                    "r2": float(dx * dx + dy * dy),
                    "depth_mm": float(d_raw) * depth_scale,
                }
            )
    return samples


def robust_median_mm(values: list[float]) -> float | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    center = float(np.median(arr))
    if arr.size < 3:
        return center
    threshold = max(30.0, 0.08 * center)
    inliers = arr[np.abs(arr - center) <= threshold]
    if inliers.size >= 3:
        return float(np.median(inliers))
    return center


def iqr_mm(values: list[float]) -> float | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    if arr.size == 1:
        return 0.0
    q1, q3 = np.percentile(arr, [25, 75])
    return float(q3 - q1)


def median_optional(values: list[float | None]) -> float | None:
    finite = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not finite:
        return None
    return float(np.median(np.asarray(finite, dtype=float)))


def choose_body_depth(
    anchor_depths: dict[int, float | None],
    body_window_mm: float,
) -> tuple[float | None, int, float | None]:
    raw_depths = [value for value in anchor_depths.values() if value is not None and np.isfinite(value)]
    if not raw_depths:
        return None, 0, None
    center = float(np.median(np.asarray(raw_depths, dtype=float)))
    inliers = [value for value in raw_depths if abs(value - center) <= body_window_mm]
    if inliers:
        center = float(np.median(np.asarray(inliers, dtype=float)))
    return center, len(inliers), iqr_mm(inliers or raw_depths)


def joint_reference_depth_mm(joint_idx: int, selected_depths: dict[int, float | None], body_depth_mm: float | None) -> float | None:
    refs: list[float | None] = []
    parent_idx = PARENT_JOINT.get(joint_idx)
    if parent_idx is not None:
        refs.append(selected_depths.get(parent_idx))
    pair_idx = PAIR_JOINT.get(joint_idx)
    if pair_idx is not None:
        refs.append(selected_depths.get(pair_idx))
    refs.append(body_depth_mm)
    return median_optional(refs)


def backproject_to_3d(x_undist: float, y_undist: float, depth_mm: float, cam: dict[str, float]) -> tuple[float, float, float]:
    xn = (x_undist - cam["cx"]) / cam["fx"]
    yn = (y_undist - cam["cy"]) / cam["fy"]
    return float(xn * depth_mm), float(yn * depth_mm), float(depth_mm)


def score_joint_quality(
    strategy: str,
    candidate_count: int,
    selected_candidate_count: int,
    depth_spread_mm: float | None,
    depth_delta_mm: float | None,
) -> float:
    if strategy.startswith("reject"):
        return 0.0

    score = 1.0
    if candidate_count < 3:
        score -= 0.25
    elif candidate_count < 6:
        score -= 0.12

    if selected_candidate_count < 3:
        score -= 0.18

    if depth_spread_mm is not None and depth_spread_mm > 160.0:
        score -= 0.18
    if depth_spread_mm is not None and depth_spread_mm > 300.0:
        score -= 0.22

    if depth_delta_mm is not None and depth_delta_mm > 220.0:
        score -= 0.18
    if depth_delta_mm is not None and depth_delta_mm > 420.0:
        score -= 0.22

    if strategy in {"local_no_ref", "local_match_ref"}:
        score -= 0.08
    if strategy == "prior_window":
        score += 0.04

    return float(np.clip(score, 0.0, 1.0))


def estimate_joint(
    joint_idx: int,
    x_px: float,
    y_px: float,
    x_undist: float,
    y_undist: float,
    depth_u16: np.ndarray,
    cam: dict[str, float],
    radius: int,
    body_depth_mm: float | None,
    joint_ref_depth_mm: float | None,
    min_prior_candidates: int,
) -> JointEstimate:
    samples = collect_depth_samples(depth_u16, x_undist, y_undist, radius, cam["depth_scale"])
    depth_values = [sample["depth_mm"] for sample in samples]
    local_depth_mm = robust_median_mm(depth_values)
    prior_window_mm = JOINT_PRIOR_WINDOW_MM.get(joint_idx, 450.0)
    effective_ref = joint_ref_depth_mm if joint_ref_depth_mm is not None else body_depth_mm

    strategy = "local_no_ref"
    chosen_depth_mm = local_depth_mm
    selected_depths = depth_values

    if joint_idx in ANCHOR_JOINTS:
        strategy = "anchor_local"
    elif effective_ref is not None:
        selected_depths = [value for value in depth_values if abs(value - effective_ref) <= prior_window_mm]
        if len(selected_depths) >= min_prior_candidates:
            chosen_depth_mm = robust_median_mm(selected_depths)
            strategy = "prior_window"
        elif local_depth_mm is not None and abs(local_depth_mm - effective_ref) <= prior_window_mm:
            chosen_depth_mm = local_depth_mm
            selected_depths = depth_values
            strategy = "local_match_ref"
        else:
            chosen_depth_mm = None
            selected_depths = []
            strategy = "reject_ref_mismatch"

    if chosen_depth_mm is None or not np.isfinite(chosen_depth_mm):
        quality_score = 0.0
        return JointEstimate(
            joint_idx=joint_idx,
            joint_name=JOINT_NAMES[joint_idx],
            x_px=x_px,
            y_px=y_px,
            undist_x_px=x_undist,
            undist_y_px=y_undist,
            depth_mm=None,
            x_mm=None,
            y_mm=None,
            z_mm=None,
            body_ref_depth_mm=body_depth_mm,
            joint_ref_depth_mm=joint_ref_depth_mm,
            candidate_count=len(depth_values),
            selected_candidate_count=len(selected_depths),
            depth_spread_mm=iqr_mm(depth_values),
            strategy=strategy,
            quality_score=quality_score,
        )

    x_mm, y_mm, z_mm = backproject_to_3d(x_undist, y_undist, chosen_depth_mm, cam)
    depth_delta_mm = abs(chosen_depth_mm - effective_ref) if effective_ref is not None else None
    quality_score = score_joint_quality(
        strategy,
        len(depth_values),
        len(selected_depths) if selected_depths else len(depth_values),
        iqr_mm(selected_depths if selected_depths else depth_values),
        depth_delta_mm,
    )
    return JointEstimate(
        joint_idx=joint_idx,
        joint_name=JOINT_NAMES[joint_idx],
        x_px=x_px,
        y_px=y_px,
        undist_x_px=x_undist,
        undist_y_px=y_undist,
        depth_mm=chosen_depth_mm,
        x_mm=x_mm,
        y_mm=y_mm,
        z_mm=z_mm,
        body_ref_depth_mm=body_depth_mm,
        joint_ref_depth_mm=joint_ref_depth_mm,
        candidate_count=len(depth_values),
        selected_candidate_count=len(selected_depths) if selected_depths else len(depth_values),
        depth_spread_mm=iqr_mm(selected_depths if selected_depths else depth_values),
        strategy=strategy,
        quality_score=quality_score,
    )


def distance_mm(point_a: JointEstimate, point_b: JointEstimate) -> float | None:
    if point_a.x_mm is None or point_b.x_mm is None:
        return None
    return float(
        np.linalg.norm(
            np.asarray([point_a.x_mm, point_a.y_mm, point_a.z_mm], dtype=float)
            - np.asarray([point_b.x_mm, point_b.y_mm, point_b.z_mm], dtype=float)
        )
    )


def edge_stem(a: int, b: int) -> str:
    return f"edge_{a}_{b}"


def load_kps_points(kps2d_path: Path) -> dict[int, tuple[float, float]]:
    kps_df = load_kps2d_csv(kps2d_path)
    valid = {}
    for _, row in kps_df.iterrows():
        try:
            joint_idx = int(row["joint_idx"])
            x = float(row["x"])
            y = float(row["y"])
            is_valid = float(row.get("valid", 0.0)) > 0.0
        except Exception:
            continue
        if 0 <= joint_idx < len(JOINT_NAMES) and is_valid and np.isfinite(x) and np.isfinite(y):
            valid[joint_idx] = (x, y)
    return valid


def derive_geometry_features(row_dict: dict[str, float | None]) -> dict[str, float | None]:
    derived = {
        "ear_to_shoulder_left_mm": row_dict.get("edge_3_5_meas_mm"),
        "ear_to_shoulder_right_mm": row_dict.get("edge_4_6_meas_mm"),
        "shoulder_width_mm": row_dict.get("edge_5_6_meas_mm"),
        "upper_arm_left_mm": row_dict.get("edge_5_7_meas_mm"),
        "upper_arm_right_mm": row_dict.get("edge_6_8_meas_mm"),
        "lower_arm_left_mm": row_dict.get("edge_7_9_meas_mm"),
        "lower_arm_right_mm": row_dict.get("edge_8_10_meas_mm"),
        "torso_left_mm": row_dict.get("edge_5_11_meas_mm"),
        "torso_right_mm": row_dict.get("edge_6_12_meas_mm"),
        "hip_width_mm": row_dict.get("edge_11_12_meas_mm"),
    }
    derived["upper_body_valid_edge_count"] = int(
        sum(
            value is not None and np.isfinite(value)
            for key, value in derived.items()
            if key.endswith("_mm")
        )
    )
    return derived


def process_frame(
    row: pd.Series,
    aligned_size: tuple[int, int],
    depth_scale: float,
    depth_radius: int,
    body_window_mm: float,
    min_prior_candidates: int,
) -> tuple[dict[str, float | None], list[dict[str, object]]]:
    depth_path = row["depth_file"]
    kps2d_path = row["kps2d_file"]
    if not isinstance(depth_path, Path) or not depth_path.exists():
        raise FileNotFoundError(f"missing depth file: {depth_path}")
    if not isinstance(kps2d_path, Path) or not kps2d_path.exists():
        raise FileNotFoundError(f"missing kps2d file: {kps2d_path}")

    depth_u16 = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth_u16 is None or depth_u16.ndim != 2:
        raise RuntimeError(f"failed to load single-channel depth image: {depth_path}")

    kps_points = load_kps_points(kps2d_path)
    cam = build_camera_params(depth_u16.shape, aligned_size, depth_scale)
    k, dist = build_camera_mats(cam)
    undistorted = {joint_idx: undistort_point(xy, k, dist) for joint_idx, xy in kps_points.items()}

    anchor_depths: dict[int, float | None] = {}
    for joint_idx in ANCHOR_JOINTS:
        if joint_idx not in undistorted:
            anchor_depths[joint_idx] = None
            continue
        samples = collect_depth_samples(
            depth_u16,
            undistorted[joint_idx][0],
            undistorted[joint_idx][1],
            depth_radius,
            cam["depth_scale"],
        )
        anchor_depths[joint_idx] = robust_median_mm([sample["depth_mm"] for sample in samples])

    body_depth_mm, body_anchor_count, body_anchor_spread_mm = choose_body_depth(anchor_depths, body_window_mm)

    joint_estimates: dict[int, JointEstimate] = {}
    selected_depths = anchor_depths.copy()
    for group in JOINT_PROCESS_ORDER:
        for joint_idx in group:
            if joint_idx not in kps_points or joint_idx not in undistorted:
                continue
            x_px, y_px = kps_points[joint_idx]
            x_undist, y_undist = undistorted[joint_idx]
            joint_ref = joint_reference_depth_mm(joint_idx, selected_depths, body_depth_mm)
            estimate = estimate_joint(
                joint_idx=joint_idx,
                x_px=x_px,
                y_px=y_px,
                x_undist=x_undist,
                y_undist=y_undist,
                depth_u16=depth_u16,
                cam=cam,
                radius=depth_radius,
                body_depth_mm=body_depth_mm,
                joint_ref_depth_mm=joint_ref,
                min_prior_candidates=min_prior_candidates,
            )
            joint_estimates[joint_idx] = estimate
            selected_depths[joint_idx] = estimate.depth_mm

    edge_values_raw: dict[str, float | None] = {}
    edge_quality: dict[str, float | None] = {}
    for a, b in SKELETON_EDGES:
        stem = edge_stem(a, b)
        estimate_a = joint_estimates.get(a)
        estimate_b = joint_estimates.get(b)
        if estimate_a is None or estimate_b is None:
            edge_values_raw[stem] = None
            edge_quality[stem] = 0.0
            continue
        dist_mm = distance_mm(estimate_a, estimate_b)
        edge_values_raw[stem] = dist_mm
        edge_quality[stem] = min(estimate_a.quality_score, estimate_b.quality_score)

    frame_update: dict[str, float | None] = {
        "recomputed_body_depth_mm": body_depth_mm,
        "recomputed_body_anchor_count": body_anchor_count,
        "recomputed_body_anchor_spread_mm": body_anchor_spread_mm,
        "recomputed_joint_valid_count": int(
            sum(estimate.depth_mm is not None and np.isfinite(estimate.depth_mm) for estimate in joint_estimates.values())
        ),
    }

    for a, b in SKELETON_EDGES:
        stem = edge_stem(a, b)
        value_raw = edge_values_raw[stem]
        frame_update[f"{stem}_meas_raw_recalc_mm"] = value_raw
        plausible = True
        if stem in UPPER_BODY_PLAUSIBLE_LIMITS_MM and value_raw is not None and np.isfinite(value_raw):
            low, high = UPPER_BODY_PLAUSIBLE_LIMITS_MM[stem]
            plausible = low <= value_raw <= high
        frame_update[f"{stem}_meas_is_plausible"] = float(plausible)
        frame_update[f"{stem}_meas_quality"] = edge_quality[stem]
        frame_update[f"{stem}_meas_mm"] = value_raw if plausible else None

    frame_update.update(derive_geometry_features(frame_update))

    joint_rows = []
    for joint_idx in range(len(JOINT_NAMES)):
        estimate = joint_estimates.get(joint_idx)
        if estimate is None:
            x_px = y_px = undist_x_px = undist_y_px = np.nan
            depth_mm = x_mm = y_mm = z_mm = body_ref = joint_ref = spread_mm = np.nan
            candidate_count = selected_candidate_count = 0
            strategy = "missing_2d"
            quality_score = 0.0
        else:
            x_px = estimate.x_px
            y_px = estimate.y_px
            undist_x_px = estimate.undist_x_px
            undist_y_px = estimate.undist_y_px
            depth_mm = estimate.depth_mm
            x_mm = estimate.x_mm
            y_mm = estimate.y_mm
            z_mm = estimate.z_mm
            body_ref = estimate.body_ref_depth_mm
            joint_ref = estimate.joint_ref_depth_mm
            spread_mm = estimate.depth_spread_mm
            candidate_count = estimate.candidate_count
            selected_candidate_count = estimate.selected_candidate_count
            strategy = estimate.strategy
            quality_score = estimate.quality_score

        joint_rows.append(
            {
                "session_id": row.get("session_id"),
                "subject_id": row.get("subject_id"),
                "posture": row.get("posture"),
                "frame_idx": int(row["frame_idx"]),
                "timestamp_ms": int(row["timestamp_ms"]),
                "joint_idx": joint_idx,
                "joint_name": JOINT_NAMES[joint_idx],
                "x_px": x_px,
                "y_px": y_px,
                "undist_x_px": undist_x_px,
                "undist_y_px": undist_y_px,
                "depth_mm": depth_mm,
                "x_mm": x_mm,
                "y_mm": y_mm,
                "z_mm": z_mm,
                "body_ref_depth_mm": body_ref,
                "joint_ref_depth_mm": joint_ref,
                "candidate_count": candidate_count,
                "selected_candidate_count": selected_candidate_count,
                "depth_spread_mm": spread_mm,
                "strategy": strategy,
                "quality_score": quality_score,
            }
        )

    return frame_update, joint_rows


def summarize_upper_body_edges(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    summary = {}
    for feature_name, (meas_col, _) in UPPER_BODY_EDGE_SPECS.items():
        orig_col = f"orig_{meas_col}" if f"orig_{meas_col}" in df.columns else meas_col
        new_col = meas_col
        edge_key = meas_col.replace("_meas_mm", "")
        orig = pd.to_numeric(df[orig_col], errors="coerce") if orig_col in df.columns else pd.Series(np.nan, index=df.index)
        new = pd.to_numeric(df[new_col], errors="coerce") if new_col in df.columns else pd.Series(np.nan, index=df.index)
        orig = orig.where(orig > 1e-3)
        new = new.where(new > 1e-3)

        stats = {
            "orig_valid_ratio": float(orig.notna().mean()),
            "new_valid_ratio": float(new.notna().mean()),
            "orig_median_mm": float(orig.dropna().median()) if orig.notna().any() else math.nan,
            "new_median_mm": float(new.dropna().median()) if new.notna().any() else math.nan,
        }
        if edge_key in UPPER_BODY_PLAUSIBLE_LIMITS_MM:
            low, high = UPPER_BODY_PLAUSIBLE_LIMITS_MM[edge_key]
            stats["orig_implausible_ratio"] = float(((orig.notna()) & ((orig < low) | (orig > high))).mean())
            stats["new_implausible_ratio"] = float(((new.notna()) & ((new < low) | (new > high))).mean())
        summary[feature_name] = stats
    return summary


def main() -> None:
    args = parse_args()
    csv_path = resolve_input_csv(args.input_path)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    aligned_size = parse_size(args.aligned_size)
    df, artifact_root = load_frame_csv(csv_path, args.artifact_root)
    output_root = args.out_dir or ((artifact_root or csv_path.parent) / "recomputed_3d")
    output_root.mkdir(parents=True, exist_ok=True)

    output_df = df.copy()
    for a, b in SKELETON_EDGES:
        meas_col = f"{edge_stem(a, b)}_meas_mm"
        if meas_col in output_df.columns:
            output_df[f"orig_{meas_col}"] = output_df[meas_col]

    joint_rows: list[dict[str, object]] = []
    processed_count = 0
    for row_idx, row in output_df.iterrows():
        if not bool(row.get("has_artifacts", False)):
            continue
        frame_update, frame_joint_rows = process_frame(
            row,
            aligned_size=aligned_size,
            depth_scale=args.depth_scale,
            depth_radius=args.depth_radius,
            body_window_mm=args.body_window_mm,
            min_prior_candidates=args.min_prior_candidates,
        )
        for key, value in frame_update.items():
            output_df.at[row_idx, key] = value
        joint_rows.extend(frame_joint_rows)
        processed_count += 1

    output_frame_csv = output_root / "frame_samples_recomputed.csv"
    output_joint_csv = output_root / "kps3d_recomputed_long.csv"
    output_summary_json = output_root / "recompute_summary.json"

    save_df = output_df.copy()
    save_df["depth_path"] = [
        str(path.resolve()) if isinstance(path, Path) and path.exists() else value
        for path, value in zip(save_df.get("depth_file", pd.Series([None] * len(save_df))), save_df.get("depth_path", pd.Series([None] * len(save_df))))
    ]
    save_df["kps2d_path"] = [
        str(path.resolve()) if isinstance(path, Path) and path.exists() else value
        for path, value in zip(save_df.get("kps2d_file", pd.Series([None] * len(save_df))), save_df.get("kps2d_path", pd.Series([None] * len(save_df))))
    ]
    save_df = save_df.drop(columns=["depth_file", "kps2d_file"], errors="ignore")

    save_df.to_csv(output_frame_csv, index=False)
    pd.DataFrame(joint_rows).to_csv(output_joint_csv, index=False)

    summary = {
        "input_csv": str(csv_path),
        "artifact_root": str(artifact_root) if artifact_root is not None else None,
        "rows_total": int(len(output_df)),
        "rows_with_artifacts": int(output_df["has_artifacts"].sum()),
        "rows_processed": int(processed_count),
        "settings": {
            "depth_radius": int(args.depth_radius),
            "body_window_mm": float(args.body_window_mm),
            "min_prior_candidates": int(args.min_prior_candidates),
            "aligned_size": {"width": aligned_size[0], "height": aligned_size[1]},
            "depth_scale": float(args.depth_scale),
        },
        "upper_body_edge_summary": summarize_upper_body_edges(output_df),
    }
    output_summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[done] frame csv: {output_frame_csv}")
    print(f"[done] joint csv: {output_joint_csv}")
    print(f"[done] summary: {output_summary_json}")
    print(
        f"[rows] total={len(output_df)} with_artifacts={int(output_df['has_artifacts'].sum())} "
        f"processed={processed_count}"
    )
    print("[upper-body]")
    for feature_name, stats in summary["upper_body_edge_summary"].items():
        implausible_text = ""
        if "orig_implausible_ratio" in stats:
            implausible_text = (
                f" orig_implausible={stats['orig_implausible_ratio']:.3f}"
                f" new_implausible={stats['new_implausible_ratio']:.3f}"
            )
        print(
            f"  {feature_name}: "
            f"orig_valid={stats['orig_valid_ratio']:.3f} "
            f"new_valid={stats['new_valid_ratio']:.3f} "
            f"orig_median={stats['orig_median_mm']:.1f} "
            f"new_median={stats['new_median_mm']:.1f}"
            f"{implausible_text}"
        )


if __name__ == "__main__":
    main()
'''
python3 tools/recompute_kps3d_from_saved_artifacts.py 'height_collect_out/黄国林-depth'

'''