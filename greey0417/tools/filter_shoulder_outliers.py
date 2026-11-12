#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


BASE_SUMMARY_COLUMNS = [
    "session_id",
    "subject_id",
    "posture",
    "height_ref_mm",
    "frame_count",
    "valid_height_count",
    "height_median_mm",
    "height_mean_mm",
    "height_std_mm",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter frame_samples.csv outliers using shoulder_meas (edge_5_6_meas_mm)"
    )
    parser.add_argument(
        "root_dir",
        type=Path,
        help="Root directory containing multiple collector session folders",
    )
    parser.add_argument(
        "--iqr-scale",
        type=float,
        default=1.5,
        help="Tukey IQR multiplier, default 1.5",
    )
    parser.add_argument(
        "--min-valid",
        type=int,
        default=8,
        help="Minimum valid shoulder_meas rows in a group before filtering",
    )
    return parser.parse_args()


def median_valid(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce")
    values = values[np.isfinite(values) & (values > 1e-3)]
    if values.empty:
        return np.nan
    return float(values.median())


def mean_valid(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce")
    values = values[np.isfinite(values) & (values > 1e-3)]
    if values.empty:
        return np.nan
    return float(values.mean())


def std_valid(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce")
    values = values[np.isfinite(values) & (values > 1e-3)]
    if values.empty:
        return np.nan
    return float(values.std(ddof=1))


def build_summary(filtered_df: pd.DataFrame) -> pd.DataFrame:
    meas_edge_cols = [c for c in filtered_df.columns if c.startswith("edge_") and c.endswith("_meas_mm")]
    est_edge_cols = [c for c in filtered_df.columns if c.startswith("edge_") and c.endswith("_est_mm")]
    rows = []

    for (subject_id, posture), group in filtered_df.groupby(["subject_id", "posture"], sort=False):
        row = {
            "session_id": group["session_id"].iloc[0] if "session_id" in group.columns and not group.empty else "",
            "subject_id": subject_id,
            "posture": posture,
            "height_ref_mm": median_valid(group["height_ref_mm"]) if "height_ref_mm" in group.columns else np.nan,
            "frame_count": int(len(group)),
            "valid_height_count": int(
                pd.to_numeric(group.get("height_best_mm", pd.Series(dtype=float)), errors="coerce")
                .pipe(lambda s: s[np.isfinite(s) & (s > 1e-3)])
                .shape[0]
            ),
            "height_median_mm": median_valid(group["height_best_mm"]) if "height_best_mm" in group.columns else np.nan,
            "height_mean_mm": mean_valid(group["height_best_mm"]) if "height_best_mm" in group.columns else np.nan,
            "height_std_mm": std_valid(group["height_best_mm"]) if "height_best_mm" in group.columns else np.nan,
        }

        for col in meas_edge_cols:
            row[col.replace("_mm", "_median_mm")] = median_valid(group[col])
        for col in est_edge_cols:
            row[col.replace("_mm", "_median_mm")] = median_valid(group[col])
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    ordered_cols = BASE_SUMMARY_COLUMNS + [c.replace("_mm", "_median_mm") for c in meas_edge_cols] + [
        c.replace("_mm", "_median_mm") for c in est_edge_cols
    ]
    existing_cols = [c for c in ordered_cols if c in summary_df.columns]
    extra_cols = [c for c in summary_df.columns if c not in existing_cols]
    return summary_df[existing_cols + extra_cols]


def filter_one_csv(csv_path: Path, iqr_scale: float, min_valid: int) -> list[dict]:
    df = pd.read_csv(csv_path)
    shoulder_col = "edge_5_6_meas_mm"
    if shoulder_col not in df.columns:
        print(f"[skip] missing {shoulder_col}: {csv_path}")
        return []

    for col in df.columns:
        if col in {"session_id", "subject_id", "posture", "height_best_src", "depth_path", "kps2d_path"}:
            continue
        try:
            df[col] = pd.to_numeric(df[col])
        except (ValueError, TypeError):
            pass

    df["shoulder_meas_is_outlier"] = False
    df["shoulder_meas_low_mm"] = np.nan
    df["shoulder_meas_high_mm"] = np.nan
    df["shoulder_meas_group_median_mm"] = np.nan

    report_rows = []

    for (subject_id, posture), group in df.groupby(["subject_id", "posture"], sort=False):
        shoulder = pd.to_numeric(group[shoulder_col], errors="coerce")
        valid = shoulder[np.isfinite(shoulder)]
        if len(valid) < min_valid:
            report_rows.append(
                {
                    "session_dir": str(csv_path.parent),
                    "subject_id": subject_id,
                    "posture": posture,
                    "total_rows": int(len(group)),
                    "valid_shoulder_rows": int(len(valid)),
                    "kept_rows": int(len(group)),
                    "dropped_rows": 0,
                    "median_mm": float(valid.median()) if len(valid) else np.nan,
                    "low_mm": np.nan,
                    "high_mm": np.nan,
                    "method": f"skip_valid<{min_valid}",
                }
            )
            continue

        q1 = float(valid.quantile(0.25))
        q3 = float(valid.quantile(0.75))
        iqr = q3 - q1
        low = q1 - iqr_scale * iqr
        high = q3 + iqr_scale * iqr
        median = float(valid.median())

        outlier_mask = shoulder.notna() & ((shoulder < low) | (shoulder > high))
        df.loc[group.index, "shoulder_meas_low_mm"] = low
        df.loc[group.index, "shoulder_meas_high_mm"] = high
        df.loc[group.index, "shoulder_meas_group_median_mm"] = median
        df.loc[group.index[outlier_mask], "shoulder_meas_is_outlier"] = True

        report_rows.append(
            {
                "session_dir": str(csv_path.parent),
                "subject_id": subject_id,
                "posture": posture,
                "total_rows": int(len(group)),
                "valid_shoulder_rows": int(len(valid)),
                "kept_rows": int((~outlier_mask).sum()),
                "dropped_rows": int(outlier_mask.sum()),
                "median_mm": median,
                "low_mm": low,
                "high_mm": high,
                "method": f"iqr*{iqr_scale}",
            }
        )

    flagged_path = csv_path.parent / "frame_samples_shoulder_flagged.csv"
    filtered_path = csv_path.parent / "frame_samples_shoulder_filtered.csv"
    summary_path = csv_path.parent / "subject_summary_shoulder_filtered.csv"

    df.to_csv(flagged_path, index=False)
    filtered_df = df.loc[~df["shoulder_meas_is_outlier"]].copy()
    filtered_df.to_csv(filtered_path, index=False)
    build_summary(filtered_df).to_csv(summary_path, index=False)

    print(
        f"[done] {csv_path.parent.name}: rows={len(df)} "
        f"kept={len(filtered_df)} dropped={int(df['shoulder_meas_is_outlier'].sum())}"
    )
    return report_rows


def main() -> None:
    args = parse_args()
    root_dir = args.root_dir
    if not root_dir.exists():
        raise FileNotFoundError(root_dir)

    frame_csvs = sorted(root_dir.glob("*/frame_samples.csv"))
    if not frame_csvs:
        raise FileNotFoundError(f"no frame_samples.csv under {root_dir}")

    all_report_rows = []
    for csv_path in frame_csvs:
        all_report_rows.extend(filter_one_csv(csv_path, args.iqr_scale, args.min_valid))

    report_df = pd.DataFrame(all_report_rows)
    report_path = root_dir / "shoulder_filter_report.csv"
    report_df.to_csv(report_path, index=False)
    print(f"[report] {report_path}")


if __name__ == "__main__":
    main()
