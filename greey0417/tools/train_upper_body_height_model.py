#!/usr/bin/env python3
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


GEOMETRY_FEATURES = [
    "ear_to_shoulder_mean_mm",
    "shoulder_width_mm",
    "upper_arm_mean_mm",
    "lower_arm_mean_mm",
    "torso_mean_mm",
    "hip_width_mm",
]

MODEL_FEATURES = GEOMETRY_FEATURES + ["is_sit"]

UPPER_BODY_EDGE_SPECS = {
    "ear_to_shoulder_left_mm": ("edge_3_5_meas_mm", "edge_3_5_est_mm"),
    "ear_to_shoulder_right_mm": ("edge_4_6_meas_mm", "edge_4_6_est_mm"),
    "shoulder_width_mm": ("edge_5_6_meas_mm", "edge_5_6_est_mm"),
    "upper_arm_left_mm": ("edge_5_7_meas_mm", "edge_5_7_est_mm"),
    "upper_arm_right_mm": ("edge_6_8_meas_mm", "edge_6_8_est_mm"),
    "lower_arm_left_mm": ("edge_7_9_meas_mm", "edge_7_9_est_mm"),
    "lower_arm_right_mm": ("edge_8_10_meas_mm", "edge_8_10_est_mm"),
    "torso_left_mm": ("edge_5_11_meas_mm", "edge_5_11_est_mm"),
    "torso_right_mm": ("edge_6_12_meas_mm", "edge_6_12_est_mm"),
    "hip_width_mm": ("edge_11_12_meas_mm", "edge_11_12_est_mm"),
}

EXCLUDED_EDGE_SPECS = [
    "edge_0_1_* (nose-eye)",
    "edge_0_2_* (nose-eye)",
    "edge_1_3_* (eye-ear)",
    "edge_2_4_* (eye-ear)",
    "edge_11_13_* (hip-knee)",
    "edge_13_15_* (knee-ankle)",
    "edge_12_14_* (hip-knee)",
    "edge_14_16_* (knee-ankle)",
]


@dataclass
class RidgeModel:
    feature_names: list[str]
    intercept_mm: float
    coefficients: np.ndarray
    impute_values: np.ndarray
    feature_means: np.ndarray
    feature_stds: np.ndarray
    ridge_lambda: float

    def predict(self, feature_df: pd.DataFrame) -> np.ndarray:
        x = feature_df[self.feature_names].to_numpy(dtype=float, copy=True)
        missing = ~np.isfinite(x)
        if missing.any():
            x[missing] = np.take(self.impute_values, np.where(missing)[1])
        return x @ self.coefficients + self.intercept_mm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit a height model from upper-body keypoint distances only. "
            "Nose/eye and lower-body edges are excluded."
        )
    )
    parser.add_argument(
        "root_dir",
        type=Path,
        help="Root directory containing height collector session folders",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory, default: <root_dir>/upper_body_height_model",
    )
    parser.add_argument(
        "--lambda-grid",
        type=str,
        default="0.1,0.3,1,3,10,30,100,300",
        help="Comma-separated ridge lambda candidates",
    )
    parser.add_argument(
        "--min-geom-features",
        type=int,
        default=4,
        help="Minimum valid upper-body geometry features required per frame",
    )
    return parser.parse_args()


def to_valid_mm(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.where(values > 1e-3)


def row_mean(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    return df[cols].mean(axis=1, skipna=True)


def choose_input_csv(session_dir: Path) -> Path | None:
    for name in ("frame_samples_shoulder_filtered.csv", "frame_samples.csv"):
        path = session_dir / name
        if path.exists():
            return path
    return None


def load_training_rows(root_dir: Path) -> pd.DataFrame:
    frames = []
    for session_dir in sorted(root_dir.iterdir()):
        if not session_dir.is_dir():
            continue
        csv_path = choose_input_csv(session_dir)
        if csv_path is None:
            continue
        df = pd.read_csv(csv_path)
        df["session_dir"] = session_dir.name
        df["source_csv"] = csv_path.name
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"no usable frame_samples csv found under {root_dir}")
    return pd.concat(frames, ignore_index=True)


def build_feature_table(raw_df: pd.DataFrame, min_geom_features: int) -> pd.DataFrame:
    df = raw_df.copy()

    for feature_name, (meas_col, est_col) in UPPER_BODY_EDGE_SPECS.items():
        meas = to_valid_mm(df[meas_col]) if meas_col in df.columns else pd.Series(np.nan, index=df.index)
        est = to_valid_mm(df[est_col]) if est_col in df.columns else pd.Series(np.nan, index=df.index)
        df[feature_name] = meas.fillna(est)

    df["ear_to_shoulder_mean_mm"] = row_mean(df, ["ear_to_shoulder_left_mm", "ear_to_shoulder_right_mm"])
    df["upper_arm_mean_mm"] = row_mean(df, ["upper_arm_left_mm", "upper_arm_right_mm"])
    df["lower_arm_mean_mm"] = row_mean(df, ["lower_arm_left_mm", "lower_arm_right_mm"])
    df["torso_mean_mm"] = row_mean(df, ["torso_left_mm", "torso_right_mm"])
    df["is_sit"] = (df["posture"].astype(str) == "sit").astype(float)

    y = pd.to_numeric(df["height_ref_mm"], errors="coerce")
    valid_geom_count = df[GEOMETRY_FEATURES].notna().sum(axis=1)
    mask = np.isfinite(y) & (valid_geom_count >= min_geom_features)
    df = df.loc[mask].copy()
    df["group_id"] = df["session_dir"].astype(str) + "/" + df["subject_id"].astype(str)
    df["height_ref_mm"] = y.loc[mask].astype(float)
    df["valid_geom_feature_count"] = valid_geom_count.loc[mask].astype(int)
    return df


def fit_ridge(
    feature_df: pd.DataFrame,
    y: np.ndarray,
    feature_names: list[str],
    ridge_lambda: float,
) -> RidgeModel:
    x = feature_df[feature_names].to_numpy(dtype=float, copy=True)
    impute_values = np.nanmedian(x, axis=0)
    missing = ~np.isfinite(x)
    if missing.any():
        x[missing] = np.take(impute_values, np.where(missing)[1])

    feature_means = x.mean(axis=0)
    feature_stds = x.std(axis=0)
    feature_stds[feature_stds < 1e-6] = 1.0

    x_std = (x - feature_means) / feature_stds
    y_center = y - y.mean()
    coef_std = np.linalg.solve(
        x_std.T @ x_std + ridge_lambda * np.eye(x_std.shape[1]),
        x_std.T @ y_center,
    )
    coefficients = coef_std / feature_stds
    intercept = float(y.mean() - feature_means @ coefficients)
    return RidgeModel(
        feature_names=feature_names,
        intercept_mm=intercept,
        coefficients=coefficients,
        impute_values=impute_values,
        feature_means=feature_means,
        feature_stds=feature_stds,
        ridge_lambda=ridge_lambda,
    )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    return {
        "mae_mm": float(np.mean(np.abs(err))),
        "rmse_mm": float(np.sqrt(np.mean(np.square(err)))),
        "bias_mm": float(np.mean(err)),
    }


def leave_one_group_out_cv(
    df: pd.DataFrame,
    feature_names: list[str],
    ridge_lambda: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    cv_rows = []
    group_rows = []

    for group_id in sorted(df["group_id"].unique()):
        train_df = df.loc[df["group_id"] != group_id].copy()
        test_df = df.loc[df["group_id"] == group_id].copy()
        model = fit_ridge(
            train_df[feature_names],
            train_df["height_ref_mm"].to_numpy(dtype=float),
            feature_names,
            ridge_lambda,
        )
        pred = model.predict(test_df[feature_names])
        fold_metrics = regression_metrics(test_df["height_ref_mm"].to_numpy(dtype=float), pred)

        fold_df = test_df[
            [
                "session_dir",
                "source_csv",
                "subject_id",
                "posture",
                "frame_idx",
                "timestamp_ms",
                "height_ref_mm",
            ]
        ].copy()
        fold_df["group_id"] = group_id
        fold_df["pred_height_mm"] = pred
        fold_df["abs_err_mm"] = np.abs(fold_df["pred_height_mm"] - fold_df["height_ref_mm"])
        cv_rows.append(fold_df)

        group_rows.append(
            {
                "group_id": group_id,
                "session_dir": test_df["session_dir"].iloc[0],
                "subject_id": test_df["subject_id"].iloc[0],
                "frame_count": int(len(test_df)),
                **fold_metrics,
            }
        )

    cv_df = pd.concat(cv_rows, ignore_index=True)
    group_df = pd.DataFrame(group_rows)
    summary = regression_metrics(cv_df["height_ref_mm"].to_numpy(dtype=float), cv_df["pred_height_mm"].to_numpy(dtype=float))
    summary["group_mean_mae_mm"] = float(group_df["mae_mm"].mean())
    summary["group_max_mae_mm"] = float(group_df["mae_mm"].max())
    summary["frame_count"] = int(len(cv_df))
    summary["group_count"] = int(len(group_df))
    return cv_df, group_df, summary


def parse_lambda_grid(text: str) -> list[float]:
    values = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        values.append(float(part))
    if not values:
        raise ValueError("empty lambda grid")
    return values


def select_best_lambda(df: pd.DataFrame, feature_names: list[str], lambda_grid: list[float]) -> tuple[float, pd.DataFrame]:
    rows = []
    for ridge_lambda in lambda_grid:
        _, group_df, summary = leave_one_group_out_cv(df, feature_names, ridge_lambda)
        rows.append(
            {
                "ridge_lambda": ridge_lambda,
                **summary,
            }
        )
    result_df = pd.DataFrame(rows).sort_values(["mae_mm", "rmse_mm", "ridge_lambda"], ascending=[True, True, True])
    best_lambda = float(result_df.iloc[0]["ridge_lambda"])
    return best_lambda, result_df


def save_model_json(
    output_path: Path,
    root_dir: Path,
    feature_df: pd.DataFrame,
    model: RidgeModel,
    lambda_results: pd.DataFrame,
    train_metrics: dict[str, float],
    cv_metrics: dict[str, float],
) -> None:
    payload = {
        "model_type": "ridge_linear_regression",
        "target": "height_ref_mm",
        "root_dir": str(root_dir),
        "source_csv_priority": ["frame_samples_shoulder_filtered.csv", "frame_samples.csv"],
        "feature_policy": {
            "used_upper_body_edges": UPPER_BODY_EDGE_SPECS,
            "derived_features": {
                "ear_to_shoulder_mean_mm": ["ear_to_shoulder_left_mm", "ear_to_shoulder_right_mm"],
                "upper_arm_mean_mm": ["upper_arm_left_mm", "upper_arm_right_mm"],
                "lower_arm_mean_mm": ["lower_arm_left_mm", "lower_arm_right_mm"],
                "torso_mean_mm": ["torso_left_mm", "torso_right_mm"],
                "is_sit": "1 if posture == sit else 0",
            },
            "excluded_edges": EXCLUDED_EDGE_SPECS,
        },
        "feature_names": model.feature_names,
        "ridge_lambda": model.ridge_lambda,
        "intercept_mm": model.intercept_mm,
        "coefficients": {
            name: float(value)
            for name, value in zip(model.feature_names, model.coefficients)
        },
        "impute_values": {
            name: float(value)
            for name, value in zip(model.feature_names, model.impute_values)
        },
        "feature_means": {
            name: float(value)
            for name, value in zip(model.feature_names, model.feature_means)
        },
        "feature_stds": {
            name: float(value)
            for name, value in zip(model.feature_names, model.feature_stds)
        },
        "dataset": {
            "rows_used": int(len(feature_df)),
            "session_count": int(feature_df["session_dir"].nunique()),
            "subject_group_count": int(feature_df["group_id"].nunique()),
            "posture_counts": feature_df["posture"].value_counts().to_dict(),
        },
        "train_metrics": train_metrics,
        "cv_metrics": cv_metrics,
        "lambda_search": lambda_results.to_dict(orient="records"),
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    root_dir = args.root_dir
    if not root_dir.exists():
        raise FileNotFoundError(root_dir)

    output_dir = args.output_dir or (root_dir / "upper_body_height_model")
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_training_rows(root_dir)
    feature_df = build_feature_table(raw_df, args.min_geom_features)
    if feature_df.empty:
        raise RuntimeError("no valid training rows after feature filtering")

    lambda_grid = parse_lambda_grid(args.lambda_grid)
    best_lambda, lambda_results = select_best_lambda(feature_df, MODEL_FEATURES, lambda_grid)
    cv_df, cv_group_df, cv_metrics = leave_one_group_out_cv(feature_df, MODEL_FEATURES, best_lambda)

    final_model = fit_ridge(
        feature_df[MODEL_FEATURES],
        feature_df["height_ref_mm"].to_numpy(dtype=float),
        MODEL_FEATURES,
        best_lambda,
    )
    train_pred = final_model.predict(feature_df[MODEL_FEATURES])
    train_metrics = regression_metrics(feature_df["height_ref_mm"].to_numpy(dtype=float), train_pred)

    pred_df = feature_df[
        [
            "session_dir",
            "source_csv",
            "subject_id",
            "posture",
            "frame_idx",
            "timestamp_ms",
            "height_ref_mm",
            "valid_geom_feature_count",
        ]
        + GEOMETRY_FEATURES
    ].copy()
    pred_df["pred_height_mm"] = train_pred
    pred_df["abs_err_mm"] = np.abs(pred_df["pred_height_mm"] - pred_df["height_ref_mm"])

    output_model = output_dir / "upper_body_height_model.json"
    output_train_pred = output_dir / "train_frame_predictions.csv"
    output_cv_pred = output_dir / "cv_frame_predictions.csv"
    output_cv_group = output_dir / "cv_group_metrics.csv"
    output_lambda = output_dir / "lambda_search.csv"
    output_dataset = output_dir / "training_rows.csv"

    save_model_json(
        output_model,
        root_dir,
        feature_df,
        final_model,
        lambda_results,
        train_metrics,
        cv_metrics,
    )
    pred_df.to_csv(output_train_pred, index=False)
    cv_df.to_csv(output_cv_pred, index=False)
    cv_group_df.to_csv(output_cv_group, index=False)
    lambda_results.to_csv(output_lambda, index=False)
    feature_df.to_csv(output_dataset, index=False)

    print(f"[done] model: {output_model}")
    print(
        f"[data] rows={len(feature_df)} sessions={feature_df['session_dir'].nunique()} "
        f"groups={feature_df['group_id'].nunique()}"
    )
    print(
        f"[train] MAE={train_metrics['mae_mm']:.3f} mm "
        f"RMSE={train_metrics['rmse_mm']:.3f} mm"
    )
    print(
        f"[cv] lambda={best_lambda:.3f} "
        f"MAE={cv_metrics['mae_mm']:.3f} mm "
        f"RMSE={cv_metrics['rmse_mm']:.3f} mm "
        f"group_mean_MAE={cv_metrics['group_mean_mae_mm']:.3f} mm"
    )
    print("[formula]")
    print(f"height_mm = {final_model.intercept_mm:.6f}")
    for name, coef in zip(final_model.feature_names, final_model.coefficients):
        sign = "+" if coef >= 0 else "-"
        print(f"  {sign} {abs(float(coef)):.6f} * {name}")


if __name__ == "__main__":
    main()
