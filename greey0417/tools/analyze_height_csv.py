#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import matplotlib
if "--interactive" not in sys.argv:
    matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from train_upper_body_height_model import UPPER_BODY_EDGE_SPECS, to_valid_mm


EDGE_LABELS = {
    "edge_0_1": "nose-left_eye",
    "edge_0_2": "nose-right_eye",
    "edge_1_3": "left_eye-left_ear",
    "edge_2_4": "right_eye-right_ear",
    "edge_3_5": "left_ear-left_shoulder",
    "edge_4_6": "right_ear-right_shoulder",
    "edge_5_6": "left_shoulder-right_shoulder",
    "edge_5_7": "left_shoulder-left_elbow",
    "edge_7_9": "left_elbow-left_wrist",
    "edge_6_8": "right_shoulder-right_elbow",
    "edge_8_10": "right_elbow-right_wrist",
    "edge_5_11": "left_shoulder-left_hip",
    "edge_6_12": "right_shoulder-right_hip",
    "edge_11_12": "left_hip-right_hip",
    "edge_11_13": "left_hip-left_knee",
    "edge_13_15": "left_knee-left_ankle",
    "edge_12_14": "right_hip-right_knee",
    "edge_14_16": "right_knee-right_ankle",
}

SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (3, 5), (4, 6), (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]

KPS_COLORS_BGR = {
    "edge": (110, 255, 255),
    "point": (0, 220, 0),
    "text": (255, 255, 255),
}

DEPTH_MIN_MM = 300.0
DEPTH_MAX_MM = 5000.0

TRAIN_FEATURE_LABELS = {
    "ear_to_shoulder_left_mm": "Left ear to shoulder",
    "ear_to_shoulder_right_mm": "Right ear to shoulder",
    "shoulder_width_mm": "Shoulder width",
    "upper_arm_left_mm": "Left upper arm",
    "upper_arm_right_mm": "Right upper arm",
    "lower_arm_left_mm": "Left lower arm",
    "lower_arm_right_mm": "Right lower arm",
    "torso_left_mm": "Left torso",
    "torso_right_mm": "Right torso",
    "hip_width_mm": "Hip width",
}

TRAIN_FEATURE_PLOT_ORDER = [
    "ear_to_shoulder_left_mm",
    "ear_to_shoulder_right_mm",
    "shoulder_width_mm",
    "upper_arm_left_mm",
    "upper_arm_right_mm",
    "lower_arm_left_mm",
    "lower_arm_right_mm",
    "torso_left_mm",
    "torso_right_mm",
    "hip_width_mm",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize and summarize height_param_collector frame_samples.csv"
    )
    parser.add_argument("csv_path", type=Path, help="Path to frame_samples.csv")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory to save plots (default: <csv_dir>/analysis_plots)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open interactive linked viewer: click a point to show depth+kps2d",
    )
    parser.add_argument(
        "--browser",
        action="store_true",
        help="Generate browser-based interactive html viewer without Qt",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Optional root containing depth_input_u16/ and kps2d/ for old csv files",
    )
    return parser.parse_args()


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
    string_cols = {"session_id", "subject_id", "posture", "height_best_src", "depth_path", "kps2d_path"}
    numeric_cols = [col for col in df.columns if col not in string_cols]
    if numeric_cols:
        df.loc[:, numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    extra_cols: dict[str, pd.Series | list[object]] = {}
    extra_cols["time_sec"] = df["timestamp_ms"] / 1000.0
    extra_cols["time_rel_sec"] = extra_cols["time_sec"].groupby(df["posture"]).transform(lambda s: s - s.min())
    for src in ["meas", "est", "best", "bbox"]:
        value_col = f"height_{src}_mm"
        if value_col in df.columns:
            extra_cols[f"height_{src}_err_mm"] = df[value_col] - df["height_ref_mm"]

    csv_dir = csv_path.parent
    if "depth_path" in df.columns:
        extra_cols["depth_file"] = df["depth_path"].apply(lambda v: resolve_optional_path(csv_dir, v))
    else:
        extra_cols["depth_file"] = [None] * len(df)
    if "kps2d_path" in df.columns:
        extra_cols["kps2d_file"] = df["kps2d_path"].apply(lambda v: resolve_optional_path(csv_dir, v))
    else:
        extra_cols["kps2d_file"] = [None] * len(df)

    df = pd.concat([df.copy(), pd.DataFrame(extra_cols, index=df.index)], axis=1)

    inferred_artifact_root = infer_artifact_root(csv_path, artifact_root)
    resolved_pairs = [resolve_artifact_files(row, inferred_artifact_root) for _, row in df.iterrows()]
    df["depth_file"] = [pair[0] for pair in resolved_pairs]
    df["kps2d_file"] = [pair[1] for pair in resolved_pairs]
    df["has_artifacts"] = [
        isinstance(depth_file, Path) and depth_file.exists() and isinstance(kps2d_file, Path) and kps2d_file.exists()
        for depth_file, kps2d_file in zip(df["depth_file"], df["kps2d_file"])
    ]
    return df, inferred_artifact_root


def print_summary(df: pd.DataFrame) -> None:
    print("\n=== Data Overview ===")
    print(f"rows: {len(df)}")
    print(f"subjects: {df['subject_id'].nunique()}")
    print(f"postures: {sorted(df['posture'].dropna().unique().tolist())}")
    print(f"artifact rows: {int(df['has_artifacts'].sum())}")

    summary_rows = []
    for posture, group in df.groupby("posture", sort=False):
        row = {
            "posture": posture,
            "frames": len(group),
            "ref_mm": group["height_ref_mm"].dropna().median(),
            "best_mm_median": group["height_best_mm"].dropna().median(),
            "best_err_mm_median": group["height_best_err_mm"].dropna().median(),
            "best_err_mm_std": group["height_best_err_mm"].dropna().std(),
            "meas_mm_median": group["height_meas_mm"].dropna().median(),
            "est_mm_median": group["height_est_mm"].dropna().median(),
            "bbox_mm_median": group["height_bbox_mm"].dropna().median(),
            "shoulder_meas_mm_median": group["edge_5_6_meas_mm"].dropna().median(),
            "shoulder_est_mm_median": group["edge_5_6_est_mm"].dropna().median(),
            "artifact_frames": int(group["has_artifacts"].sum()),
        }
        summary_rows.append(row)
    print(pd.DataFrame(summary_rows).to_string(index=False))


def save_height_timeseries(df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=False)
    posture_order = list(df["posture"].dropna().unique())
    colors = {
        "height_ref_mm": "#111111",
        "height_meas_mm": "#1f77b4",
        "height_est_mm": "#ff7f0e",
        "height_bbox_mm": "#2ca02c",
        "height_best_mm": "#d62728",
    }

    for ax, posture in zip(axes, posture_order[:2]):
        group = df[df["posture"] == posture].sort_values("time_rel_sec")
        for col, color in colors.items():
            if col not in group.columns:
                continue
            ax.plot(group["time_rel_sec"], group[col], label=col, linewidth=1.6, alpha=0.9, color=color)
        artifact_group = group[group["has_artifacts"]]
        if not artifact_group.empty:
            ax.scatter(
                artifact_group["time_rel_sec"],
                artifact_group["height_best_mm"],
                s=10,
                color="#9467bd",
                alpha=0.8,
                label="artifact frame",
            )
        ax.set_title(f"{posture} height over time")
        ax.set_xlabel("time (sec)")
        ax.set_ylabel("height (mm)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=9)

    if len(posture_order) == 1:
        axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(out_dir / "height_timeseries.png", dpi=160)
    plt.close(fig)


def save_height_error_boxplot(df: pd.DataFrame, out_dir: Path) -> None:
    metrics = [
        ("height_meas_err_mm", "meas"),
        ("height_est_err_mm", "est"),
        ("height_bbox_err_mm", "bbox"),
        ("height_best_err_mm", "best"),
    ]
    posture_order = list(df["posture"].dropna().unique())
    fig, axes = plt.subplots(1, len(posture_order), figsize=(7 * max(1, len(posture_order)), 6), sharey=True)
    if len(posture_order) == 1:
        axes = [axes]

    for ax, posture in zip(axes, posture_order):
        group = df[df["posture"] == posture]
        data = [group[col].dropna() for col, _ in metrics]
        labels = [label for _, label in metrics]
        ax.boxplot(data, tick_labels=labels, showfliers=False)
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{posture} height error vs reference")
        ax.set_ylabel("error (mm)")
        ax.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "height_error_boxplot.png", dpi=160)
    plt.close(fig)


def save_shoulder_plot(df: pd.DataFrame, out_dir: Path) -> None:
    if "edge_5_6_meas_mm" not in df.columns or "edge_5_6_est_mm" not in df.columns:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, posture in zip(axes, list(df["posture"].dropna().unique())[:2]):
        group = df[df["posture"] == posture].sort_values("time_rel_sec")
        ax.plot(group["time_rel_sec"], group["edge_5_6_meas_mm"], label="shoulder_meas", color="#1f77b4")
        ax.plot(group["time_rel_sec"], group["edge_5_6_est_mm"], label="shoulder_est", color="#ff7f0e")
        ax.set_title(f"{posture} shoulder width")
        ax.set_xlabel("time (sec)")
        ax.set_ylabel("distance (mm)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")

    if df["posture"].nunique() == 1:
        axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(out_dir / "shoulder_width_timeseries.png", dpi=160)
    plt.close(fig)


def build_training_feature_df(df: pd.DataFrame) -> pd.DataFrame:
    feature_df = df.copy()
    for feature_name, (meas_col, _) in UPPER_BODY_EDGE_SPECS.items():
        feature_df[feature_name] = (
            to_valid_mm(feature_df[meas_col])
            if meas_col in feature_df.columns
            else pd.Series(np.nan, index=feature_df.index)
        )
    return feature_df


def save_upper_body_training_feature_plot(df: pd.DataFrame, out_dir: Path) -> None:
    feature_df = build_training_feature_df(df)
    posture_order = list(feature_df["posture"].dropna().unique())
    if not posture_order:
        return

    palette = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#8c564b", "#17becf"]
    ncols = 2
    nrows = int(np.ceil(len(TRAIN_FEATURE_PLOT_ORDER) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.1 * nrows), sharex=False)
    axes_flat = np.atleast_1d(axes).flatten()

    for ax, feature_name in zip(axes_flat, TRAIN_FEATURE_PLOT_ORDER):
        plotted = False
        for idx, posture in enumerate(posture_order):
            group = feature_df[feature_df["posture"] == posture].sort_values("time_rel_sec")
            if feature_name not in group.columns:
                continue

            time_values = pd.to_numeric(group["time_rel_sec"], errors="coerce")
            values = pd.to_numeric(group[feature_name], errors="coerce")
            valid_mask = time_values.notna()
            if not valid_mask.any():
                continue

            ax.plot(
                time_values.loc[valid_mask],
                values.loc[valid_mask],
                label=posture,
                linewidth=1.6,
                alpha=0.9,
                color=palette[idx % len(palette)],
            )
            plotted = plotted or values.loc[valid_mask].notna().any()

        if not plotted:
            ax.text(
                0.5,
                0.5,
                "no valid measured data",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color="#666666",
            )

        ax.set_title(TRAIN_FEATURE_LABELS.get(feature_name, feature_name))
        ax.set_xlabel("time (sec)")
        ax.set_ylabel("distance (mm)")
        ax.grid(True, alpha=0.25)

    for ax in axes_flat[len(TRAIN_FEATURE_PLOT_ORDER):]:
        ax.axis("off")

    handles, labels = [], []
    for ax in axes_flat[:len(TRAIN_FEATURE_PLOT_ORDER)]:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            break
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)), frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
    else:
        fig.tight_layout()

    fig.savefig(out_dir / "upper_body_training_feature_timeseries.png", dpi=160)
    plt.close(fig)


def save_edge_posture_compare(df: pd.DataFrame, out_dir: Path) -> None:
    records = []
    for edge_key, edge_name in EDGE_LABELS.items():
        meas_col = f"{edge_key}_meas_mm"
        est_col = f"{edge_key}_est_mm"
        if meas_col not in df.columns or est_col not in df.columns:
            continue
        for posture, group in df.groupby("posture", sort=False):
            records.append(
                {
                    "edge": edge_name,
                    "posture": posture,
                    "meas_median": group[meas_col].dropna().median(),
                    "est_median": group[est_col].dropna().median(),
                }
            )
    if not records:
        return
    summary = pd.DataFrame(records)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharey=True)
    for ax, value_col, title in [
        (axes[0], "meas_median", "Measured depth edge median"),
        (axes[1], "est_median", "Estimated depth edge median"),
    ]:
        pivot = summary.pivot(index="edge", columns="posture", values=value_col)
        pivot.plot(kind="barh", ax=ax, width=0.8)
        ax.set_title(title)
        ax.set_xlabel("distance (mm)")
        ax.grid(True, axis="x", alpha=0.25)
        ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_dir / "edge_posture_compare.png", dpi=160)
    plt.close(fig)


def save_height_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, posture in zip(axes, list(df["posture"].dropna().unique())[:2]):
        group = df[df["posture"] == posture]
        series = group["height_best_mm"].dropna()
        ax.hist(series, bins=24, alpha=0.8, color="#d62728")
        ref = group["height_ref_mm"].dropna().median()
        if pd.notna(ref):
            ax.axvline(ref, color="black", linestyle="--", linewidth=1.2, label=f"ref={ref:.1f}mm")
        ax.set_title(f"{posture} best-height distribution")
        ax.set_xlabel("height_best_mm")
        ax.set_ylabel("count")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(loc="best")

    if df["posture"].nunique() == 1:
        axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(out_dir / "height_distribution.png", dpi=160)
    plt.close(fig)


def load_kps2d_csv(kps2d_path: Path) -> pd.DataFrame:
    kps_df = pd.read_csv(kps2d_path)
    for col in ["joint_idx", "x", "y", "valid"]:
        if col in kps_df.columns:
            kps_df[col] = pd.to_numeric(kps_df[col], errors="coerce")
    if "valid" in kps_df.columns:
        kps_df = kps_df[kps_df["valid"] > 0]
    return kps_df


def depth_to_color(depth_u16: np.ndarray) -> np.ndarray:
    depth_u16 = depth_u16.astype(np.uint16, copy=False)
    mask = depth_u16 > 0
    depth_mm = depth_u16.astype(np.float32)
    depth_norm = np.clip((depth_mm - DEPTH_MIN_MM) / max(1.0, DEPTH_MAX_MM - DEPTH_MIN_MM), 0.0, 1.0)
    depth_u8 = (depth_norm * 255.0).astype(np.uint8)
    depth_u8[~mask] = 0
    color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
    color[~mask] = 0
    return color


def render_depth_with_kps(row: pd.Series) -> np.ndarray:
    depth_path = row.get("depth_file")
    kps2d_path = row.get("kps2d_file")
    if not isinstance(depth_path, Path) or not depth_path.exists():
        raise FileNotFoundError(f"missing depth file for frame {row.get('frame_idx')}: {depth_path}")
    if not isinstance(kps2d_path, Path) or not kps2d_path.exists():
        raise FileNotFoundError(f"missing kps2d file for frame {row.get('frame_idx')}: {kps2d_path}")

    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise RuntimeError(f"failed to load depth png: {depth_path}")
    if depth.ndim != 2:
        raise RuntimeError(f"expected single-channel depth image: {depth_path}")

    vis = depth_to_color(depth)
    kps_df = load_kps2d_csv(kps2d_path)
    valid_points = {}
    for _, joint in kps_df.iterrows():
        joint_idx = int(joint["joint_idx"])
        x = float(joint["x"])
        y = float(joint["y"])
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        valid_points[joint_idx] = (x, y)

    for a, b in SKELETON_EDGES:
        if a not in valid_points or b not in valid_points:
            continue
        pa = tuple(int(round(v)) for v in valid_points[a])
        pb = tuple(int(round(v)) for v in valid_points[b])
        cv2.line(vis, pa, pb, KPS_COLORS_BGR["edge"], 2, cv2.LINE_AA)

    for joint_idx, (x, y) in valid_points.items():
        pt = (int(round(x)), int(round(y)))
        cv2.circle(vis, pt, 4, KPS_COLORS_BGR["point"], -1, cv2.LINE_AA)
        cv2.putText(
            vis,
            str(joint_idx),
            (pt[0] + 5, pt[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            KPS_COLORS_BGR["text"],
            1,
            cv2.LINE_AA,
        )

    info_lines = [
        f"{row['posture']} frame={int(row['frame_idx'])} t={row['time_rel_sec']:.2f}s",
        f"ref={row['height_ref_mm']:.1f} best={row['height_best_mm']:.1f} err={row['height_best_err_mm']:.1f}",
        f"meas={row['height_meas_mm']:.1f} est={row['height_est_mm']:.1f} bbox={row['height_bbox_mm']:.1f}",
    ]
    for i, line in enumerate(info_lines):
        cv2.putText(vis, line, (8, 22 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, KPS_COLORS_BGR["text"], 1, cv2.LINE_AA)

    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def has_artifact_columns(df: pd.DataFrame) -> bool:
    return "depth_file" in df.columns and "kps2d_file" in df.columns and bool(df["has_artifacts"].any())


def safe_float(value) -> float | None:
    try:
        f = float(value)
    except Exception:
        return None
    return f if np.isfinite(f) else None


def pick_example_rows(group: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    valid = group[group["has_artifacts"]].copy()
    if valid.empty:
        return []

    valid = valid.sort_values("time_rel_sec")
    examples: list[tuple[str, pd.Series]] = []
    used_indices = set()

    def add_example(label: str, index_value) -> None:
        if index_value is None or index_value in used_indices:
            return
        used_indices.add(index_value)
        examples.append((label, valid.loc[index_value]))

    err = valid["height_best_err_mm"].abs()
    if not err.dropna().empty:
        add_example("closest-ref", err.idxmin())
        add_example("largest-error", err.idxmax())
    if not valid["height_best_mm"].dropna().empty:
        median_val = valid["height_best_mm"].median()
        median_idx = (valid["height_best_mm"] - median_val).abs().idxmin()
        add_example("median-best", median_idx)
    if not examples:
        add_example("first", valid.index[0])
    return examples


def save_artifact_examples(df: pd.DataFrame, out_dir: Path) -> None:
    if not has_artifact_columns(df):
        return

    chosen: list[tuple[str, pd.Series]] = []
    for posture in df["posture"].dropna().unique():
        group = df[df["posture"] == posture]
        for label, row in pick_example_rows(group):
            chosen.append((f"{posture}: {label}", row))

    if not chosen:
        return

    ncols = min(3, len(chosen))
    nrows = int(np.ceil(len(chosen) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4.5 * nrows))
    axes_arr = np.atleast_1d(axes).reshape(nrows, ncols)

    for ax, (title, row) in zip(axes_arr.flat, chosen):
        img = render_depth_with_kps(row)
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")

    for ax in axes_arr.flat[len(chosen):]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_dir / "artifact_examples.png", dpi=160)
    plt.close(fig)


def write_browser_artifacts(df: pd.DataFrame, out_dir: Path) -> list[dict]:
    valid = df[df["has_artifacts"]].copy()
    if valid.empty:
        return []

    artifact_dir = out_dir / "browser_artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for _, row in valid.sort_values(["posture", "time_rel_sec", "frame_idx"]).iterrows():
        artifact_stem = build_artifact_stem(row)
        if not artifact_stem:
            artifact_stem = f"frame_{int(row['frame_idx']):06d}"
        image_path = artifact_dir / f"{artifact_stem}_overlay.png"
        if not image_path.exists():
            img_rgb = render_depth_with_kps(row)
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(image_path), img_bgr)

        records.append(
            {
                "posture": str(row["posture"]),
                "frame_idx": int(row["frame_idx"]),
                "timestamp_ms": int(row["timestamp_ms"]),
                "time_rel_sec": safe_float(row["time_rel_sec"]),
                "height_ref_mm": safe_float(row.get("height_ref_mm")),
                "height_best_mm": safe_float(row.get("height_best_mm")),
                "height_best_err_mm": safe_float(row.get("height_best_err_mm")),
                "height_meas_mm": safe_float(row.get("height_meas_mm")),
                "height_est_mm": safe_float(row.get("height_est_mm")),
                "height_bbox_mm": safe_float(row.get("height_bbox_mm")),
                "shoulder_meas_mm": safe_float(row.get("edge_5_6_meas_mm")),
                "shoulder_est_mm": safe_float(row.get("edge_5_6_est_mm")),
                "image_rel_path": image_path.relative_to(out_dir).as_posix(),
            }
        )
    return records


def build_browser_plot_html(browser_records: list[dict]) -> str:
    posture_order = []
    for rec in browser_records:
        if rec["posture"] not in posture_order:
            posture_order.append(rec["posture"])
    if not posture_order:
        return ""

    fig = make_subplots(
        rows=max(1, len(posture_order)),
        cols=1,
        shared_xaxes=False,
        subplot_titles=[f"{posture} height_best_mm" for posture in posture_order],
        vertical_spacing=0.12,
    )

    trace_index_to_posture = []
    for row_idx, posture in enumerate(posture_order, start=1):
        group = [rec for rec in browser_records if rec["posture"] == posture]
        x = [rec["time_rel_sec"] for rec in group]
        y = [rec["height_best_mm"] for rec in group]
        marker_color = [abs(rec["height_best_err_mm"] or 0.0) for rec in group]
        custom = list(range(len(group)))

        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines+markers",
                line={"color": "#d62728", "width": 1.5},
                marker={
                    "size": 7,
                    "color": marker_color,
                    "colorscale": "Turbo",
                    "showscale": row_idx == 1,
                    "colorbar": {"title": "|best err| mm"},
                },
                customdata=custom,
                name=posture,
                hovertemplate=(
                    "posture=%{text}<br>"
                    "time=%{x:.2f}s<br>"
                    "best=%{y:.1f}mm<br>"
                    "|err|=%{marker.color:.1f}mm<extra></extra>"
                ),
                text=[posture] * len(group),
            ),
            row=row_idx,
            col=1,
        )
        trace_index_to_posture.append(posture)

        ref_vals = [rec["height_ref_mm"] for rec in group if rec["height_ref_mm"] is not None]
        if ref_vals:
            ref = float(np.median(ref_vals))
            fig.add_hline(y=ref, line_dash="dash", line_color="black", row=row_idx, col=1)

        fig.update_yaxes(title_text="height_best_mm", row=row_idx, col=1)
        fig.update_xaxes(title_text="time (sec)", row=row_idx, col=1)

    fig.update_layout(
        height=360 * max(1, len(posture_order)),
        margin={"l": 60, "r": 20, "t": 70, "b": 45},
        showlegend=False,
        template="plotly_white",
    )
    return pio.to_html(fig, include_plotlyjs=True, full_html=False, div_id="height-browser-plot")


def save_browser_viewer(df: pd.DataFrame, out_dir: Path) -> Path | None:
    if not has_artifact_columns(df):
        return None

    browser_records = write_browser_artifacts(df, out_dir)
    if not browser_records:
        return None

    plot_html = build_browser_plot_html(browser_records)
    payload = json.dumps(browser_records, ensure_ascii=False)
    html_path = out_dir / "browser_viewer.html"
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Height CSV Browser Viewer</title>
  <style>
    :root {{
      --bg: #f3efe6;
      --panel: #fffdf8;
      --line: #d9d1c3;
      --text: #1e1c18;
      --muted: #6b6458;
      --accent: #b64a3a;
    }}
    body {{
      margin: 0;
      font-family: "Noto Sans SC", "PingFang SC", "Microsoft YaHei", sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at top left, #fff9ef 0%, transparent 28%),
        linear-gradient(180deg, #efe5d4 0%, var(--bg) 58%);
    }}
    .shell {{
      max-width: 1680px;
      margin: 0 auto;
      padding: 24px;
      display: grid;
      grid-template-columns: 1.4fr 1fr;
      gap: 20px;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 18px;
      box-shadow: 0 18px 50px rgba(42, 28, 16, 0.08);
      overflow: hidden;
    }}
    .panel-header {{
      padding: 16px 18px 10px;
      border-bottom: 1px solid rgba(0, 0, 0, 0.06);
    }}
    .eyebrow {{
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--muted);
      margin-bottom: 6px;
    }}
    .title {{
      font-size: 22px;
      font-weight: 700;
    }}
    .subtitle {{
      margin-top: 6px;
      color: var(--muted);
      font-size: 13px;
    }}
    .plot-wrap {{
      padding: 10px 12px 16px;
    }}
    .viewer {{
      display: grid;
      grid-template-rows: auto auto 1fr;
      min-height: 840px;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      padding: 16px 18px 6px;
    }}
    .metric {{
      background: #f8f3ea;
      border: 1px solid #eadfcb;
      border-radius: 14px;
      padding: 12px;
    }}
    .metric-label {{
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 5px;
    }}
    .metric-value {{
      font-size: 22px;
      font-weight: 700;
      color: var(--accent);
    }}
    .meta {{
      padding: 6px 18px 12px;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.55;
      white-space: pre-line;
    }}
    .image-box {{
      padding: 0 18px 18px;
    }}
    .image-box img {{
      width: 100%;
      height: auto;
      display: block;
      border-radius: 16px;
      border: 1px solid #d8cdb8;
      background: #111;
    }}
    .empty {{
      padding: 24px 18px 28px;
      color: var(--muted);
      font-size: 14px;
    }}
    @media (max-width: 1100px) {{
      .shell {{
        grid-template-columns: 1fr;
      }}
      .viewer {{
        min-height: 0;
      }}
    }}
  </style>
</head>
<body>
  <div class="shell">
    <section class="panel">
      <div class="panel-header">
        <div class="eyebrow">Browser Viewer</div>
        <div class="title">Height / Frame Linkage</div>
        <div class="subtitle">Click a point on the left. The right panel switches to the matched depth+kps2d overlay.</div>
      </div>
      <div class="plot-wrap">
        {plot_html}
      </div>
    </section>
    <section class="panel viewer">
      <div class="panel-header">
        <div class="eyebrow">Selected Frame</div>
        <div class="title" id="frame-title">Waiting for selection</div>
        <div class="subtitle">This view is fully local and does not depend on Qt.</div>
      </div>
      <div class="metrics">
        <div class="metric"><div class="metric-label">Reference Height</div><div class="metric-value" id="metric-ref">-</div></div>
        <div class="metric"><div class="metric-label">Best Height</div><div class="metric-value" id="metric-best">-</div></div>
        <div class="metric"><div class="metric-label">Best Error</div><div class="metric-value" id="metric-err">-</div></div>
        <div class="metric"><div class="metric-label">Measured Height</div><div class="metric-value" id="metric-meas">-</div></div>
        <div class="metric"><div class="metric-label">Estimated Height</div><div class="metric-value" id="metric-est">-</div></div>
        <div class="metric"><div class="metric-label">BBox Height</div><div class="metric-value" id="metric-bbox">-</div></div>
      </div>
      <div class="meta" id="frame-meta">No frame selected yet.</div>
      <div class="image-box">
        <img id="frame-image" alt="depth and keypoints overlay">
      </div>
    </section>
  </div>
  <script>
    const FRAME_RECORDS = {payload};
    const postureBuckets = {{}};
    for (const rec of FRAME_RECORDS) {{
      if (!postureBuckets[rec.posture]) postureBuckets[rec.posture] = [];
      postureBuckets[rec.posture].push(rec);
    }}
    const postureOrder = Object.keys(postureBuckets);
    const plotDiv = document.getElementById('height-browser-plot');
    const titleEl = document.getElementById('frame-title');
    const metaEl = document.getElementById('frame-meta');
    const imageEl = document.getElementById('frame-image');

    function fmt(v) {{
      return (v === null || v === undefined || Number.isNaN(v)) ? 'N/A' : `${{v.toFixed(1)}} mm`;
    }}

    function setMetric(id, value) {{
      document.getElementById(id).textContent = fmt(value);
    }}

    function updateFrame(rec) {{
      titleEl.textContent = `${{rec.posture}} | frame ${{rec.frame_idx}} | t=${{(rec.time_rel_sec ?? 0).toFixed(2)}}s`;
      metaEl.textContent =
        `timestamp_ms: ${{rec.timestamp_ms}}\\n` +
        `shoulder_meas: ${{fmt(rec.shoulder_meas_mm)}} | shoulder_est: ${{fmt(rec.shoulder_est_mm)}}\\n` +
        `image: ${{rec.image_rel_path}}`;
      imageEl.src = encodeURI(rec.image_rel_path);
      setMetric('metric-ref', rec.height_ref_mm);
      setMetric('metric-best', rec.height_best_mm);
      setMetric('metric-err', rec.height_best_err_mm);
      setMetric('metric-meas', rec.height_meas_mm);
      setMetric('metric-est', rec.height_est_mm);
      setMetric('metric-bbox', rec.height_bbox_mm);
    }}

    if (FRAME_RECORDS.length > 0) {{
      updateFrame(FRAME_RECORDS[0]);
    }}

    plotDiv.on('plotly_click', function(ev) {{
      const pt = ev.points && ev.points[0];
      if (!pt) return;
      const traceIdx = pt.curveNumber;
      const pointIdx = pt.customdata;
      const posture = postureOrder[traceIdx];
      const group = postureBuckets[posture] || [];
      const rec = group[pointIdx];
      if (rec) updateFrame(rec);
    }});
  </script>
</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8")
    return html_path


def launch_interactive_viewer(df: pd.DataFrame) -> None:
    valid = df[df["has_artifacts"]].copy()
    if valid.empty:
        print("\n[viewer] no depth_path/kps2d_path artifacts available in this csv")
        return

    valid = valid.sort_values(["posture", "time_rel_sec", "frame_idx"])
    posture_order = list(valid["posture"].dropna().unique())

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 1.0])
    plot_axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[1, 0]),
    ]
    image_ax = fig.add_subplot(gs[:, 1])

    scatter_to_group = {}
    selection_artists = []
    cache: dict[int, np.ndarray] = {}

    def get_image(row: pd.Series) -> np.ndarray:
        frame_idx = int(row["frame_idx"])
        if frame_idx not in cache:
            cache[frame_idx] = render_depth_with_kps(row)
        return cache[frame_idx]

    def update_selection(row: pd.Series) -> None:
        while selection_artists:
            artist = selection_artists.pop()
            artist.remove()

        for scatter, group in scatter_to_group.items():
            matched = group[group["frame_idx"] == row["frame_idx"]]
            if matched.empty:
                continue
            selected = matched.iloc[0]
            selection_artists.append(
                scatter.axes.scatter(
                    [selected["time_rel_sec"]],
                    [selected["height_best_mm"]],
                    s=80,
                    facecolors="none",
                    edgecolors="black",
                    linewidths=1.5,
                    zorder=5,
                )
            )

        image_ax.clear()
        image_ax.imshow(get_image(row))
        image_ax.axis("off")
        title = (
            f"{row['posture']} frame={int(row['frame_idx'])} "
            f"time={row['time_rel_sec']:.2f}s ref={row['height_ref_mm']:.1f}mm\n"
            f"best={row['height_best_mm']:.1f} meas={row['height_meas_mm']:.1f} "
            f"est={row['height_est_mm']:.1f} bbox={row['height_bbox_mm']:.1f}"
        )
        image_ax.set_title(title, fontsize=11)
        fig.canvas.draw_idle()

    for ax, posture in zip(plot_axes, posture_order[:2]):
        group = valid[valid["posture"] == posture].copy()
        if group.empty:
            ax.axis("off")
            continue

        color_values = group["height_best_err_mm"].abs().fillna(0.0)
        ax.plot(group["time_rel_sec"], group["height_best_mm"], color="#d62728", linewidth=1.2, alpha=0.6)
        scatter = ax.scatter(
            group["time_rel_sec"],
            group["height_best_mm"],
            c=color_values,
            cmap="coolwarm",
            s=24,
            alpha=0.9,
            picker=True,
        )
        scatter_to_group[scatter] = group.reset_index(drop=True)
        ref_val = group["height_ref_mm"].dropna().median()
        if pd.notna(ref_val):
            ax.axhline(ref_val, color="black", linestyle="--", linewidth=1.0)
        ax.set_title(f"{posture} linked view (pick a point)")
        ax.set_xlabel("time (sec)")
        ax.set_ylabel("height_best_mm")
        ax.grid(True, alpha=0.25)

    if len(posture_order) == 1:
        plot_axes[1].axis("off")

    def on_pick(event) -> None:
        artist = event.artist
        if artist not in scatter_to_group or len(event.ind) == 0:
            return
        group = scatter_to_group[artist]
        row = group.iloc[int(event.ind[0])]
        update_selection(row)

    def on_click(event) -> None:
        for scatter, group in scatter_to_group.items():
            ax = scatter.axes
            if event.inaxes != ax or event.xdata is None or event.ydata is None:
                continue
            distance = (group["time_rel_sec"] - event.xdata) ** 2 + ((group["height_best_mm"] - event.ydata) / 200.0) ** 2
            if distance.dropna().empty:
                return
            row = group.loc[distance.idxmin()]
            update_selection(row)
            return

    first_row = valid.iloc[0]
    update_selection(first_row)
    fig.canvas.mpl_connect("pick_event", on_pick)
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.tight_layout()
    plt.show()


def main() -> None:
    args = parse_args()
    csv_path = args.csv_path
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    out_dir = args.out_dir or (csv_path.parent / "analysis_plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    df, artifact_root = load_frame_csv(csv_path, args.artifact_root)
    if artifact_root is not None:
        print(f"\n=== Artifact Root ===\n{artifact_root}")
        if not df["has_artifacts"].any():
            candidate_csv = artifact_root / "frame_samples.csv"
            if candidate_csv.exists() and candidate_csv != csv_path:
                print(
                    "\n[hint] artifact root was found, but no rows matched this csv. "
                    f"Try the paired csv instead:\n{candidate_csv}"
                )
    print_summary(df)
    save_height_timeseries(df, out_dir)
    save_height_error_boxplot(df, out_dir)
    save_shoulder_plot(df, out_dir)
    save_upper_body_training_feature_plot(df, out_dir)
    save_edge_posture_compare(df, out_dir)
    save_height_distribution(df, out_dir)
    save_artifact_examples(df, out_dir)
    browser_html_path = save_browser_viewer(df, out_dir) if args.browser else None

    print("\n=== Output Files ===")
    for p in sorted(out_dir.glob("*.png")):
        print(p)
    if browser_html_path is not None:
        print(browser_html_path)

    if args.interactive:
        launch_interactive_viewer(df)


if __name__ == "__main__":
    main()
'''
python3 tools/analyze_height_csv.py 'height_collect_out/黄国林/frame_samples.csv' --out-dir /tmp/height_analysis_test

python3 tools/analyze_height_csv.py 'height_collect_out/黄国林-depth/recomputed_3d/frame_samples_recomputed.csv'
'''
