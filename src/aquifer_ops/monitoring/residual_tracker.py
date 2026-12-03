"""Realized residual and concept-drift tracker for AquiferOps-BLR."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from aquifer_ops.monitoring.evidently_drift import (
    DEFAULT_DRIFT_CONFIG,
    load_drift_config,
)

DEFAULT_BACKTEST_REPORT = Path("reports/phase2_backtest.json")
DEFAULT_PREDICTIONS_PATH = Path("data/curated/backtest_predictions.parquet")

ACTIVE_MODEL_BY_HORIZON: dict[int, str] = {
    7: "seasonal_naive",
    14: "lstm_torch",
    30: "lstm_torch",
}


def load_baseline_rmse(backtest_report_path: Path = DEFAULT_BACKTEST_REPORT) -> dict[int, float]:
    """Load Bengaluru-cohort baseline validation RMSE per horizon from Phase 2 report."""
    report = json.loads(backtest_report_path.read_text(encoding="utf-8"))
    cohort_metrics = report["cohort_metrics"]
    baselines: dict[int, float] = {}
    for h, model_name in ACTIVE_MODEL_BY_HORIZON.items():
        rmse = cohort_metrics[model_name]["bengaluru"][f"h{h}"]["rmse"]
        if rmse is None or rmse <= 0:
            raise ValueError(f"Invalid baseline RMSE for {model_name} h={h}: {rmse}")
        baselines[h] = float(rmse)
    return baselines


def score_realized_telemetry(
    predictions_df: pl.DataFrame,
    realized_telemetry_df: pl.DataFrame,
) -> pl.DataFrame:
    """Attach newly arrived realized ground-truth depths onto issued forecast rows."""
    actuals = realized_telemetry_df.select(
        [
            pl.col("station_id"),
            pl.col("date").cast(pl.Date).alias("target_date"),
            pl.col("depth_bgl_m").alias("_new_y_true"),
        ]
    )
    joined = predictions_df.with_columns(pl.col("target_date").cast(pl.Date)).join(
        actuals, on=["station_id", "target_date"], how="inner"
    )
    return joined.with_columns(
        pl.col("_new_y_true").alias("y_true_depth_m"),
        (pl.col("y_pred_depth_m") - pl.col("_new_y_true")).alias("residual_m"),
    ).drop("_new_y_true")


def run_residual_tracker(
    predictions_df: pl.DataFrame | None = None,
    *,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    backtest_report_path: Path = DEFAULT_BACKTEST_REPORT,
    config_path: Path = DEFAULT_DRIFT_CONFIG,
    baseline_rmse: dict[int, float] | None = None,
    realized_telemetry_df: pl.DataFrame | None = None,
    window_days: int | None = None,
) -> dict[str, Any]:
    """Compute rolling realized RMSE ratio and directional bias on Bengaluru cohort."""
    cfg = load_drift_config(config_path)
    win_days = int(window_days if window_days is not None else cfg["window_days"])
    rmse_ratio_retrain = float(cfg["rmse_ratio_retrain"])
    bias_retrain_m = float(cfg["directional_bias_retrain_m"])

    baselines = baseline_rmse if baseline_rmse is not None else load_baseline_rmse(backtest_report_path)
    preds = predictions_df if predictions_df is not None else pl.read_parquet(predictions_path)

    if realized_telemetry_df is not None:
        preds = score_realized_telemetry(preds, realized_telemetry_df)

    blr = preds.filter(
        (pl.col("is_bengaluru") == 1)
        & pl.col("y_true_depth_m").is_not_null()
        & pl.col("y_pred_depth_m").is_not_null()
    ).with_columns(pl.col("target_date").cast(pl.Date))

    # Filter to the active model per horizon (seasonal_naive h=7, lstm_torch h=14,30)
    active_parts: list[pl.DataFrame] = []
    for h, model_name in ACTIVE_MODEL_BY_HORIZON.items():
        part = blr.filter((pl.col("horizon") == h) & (pl.col("model") == model_name))
        if not part.is_empty():
            active_parts.append(part)

    if not active_parts:
        raise ValueError("No realized Bengaluru predictions found for active models.")

    active_df = pl.concat(active_parts, how="vertical")
    max_target_d: date = active_df["target_date"].max()  # type: ignore[assignment]
    min_target_d = max_target_d - timedelta(days=win_days - 1)
    recent = active_df.filter(
        (pl.col("target_date") >= min_target_d) & (pl.col("target_date") <= max_target_d)
    )

    by_horizon: dict[str, Any] = {}
    ratios: list[float] = []
    biases: list[float] = []

    for h in sorted(ACTIVE_MODEL_BY_HORIZON):
        sub = recent.filter(pl.col("horizon") == h)
        if sub.is_empty():
            continue
        y_true = sub["y_true_depth_m"].to_numpy().astype(np.float64)
        y_pred = sub["y_pred_depth_m"].to_numpy().astype(np.float64)
        rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
        # positive bias = actual depth deeper than predicted (under-predicting drawdown)
        bias_m = float(np.mean(y_true - y_pred))
        base = float(baselines[h])
        ratio = rmse / base
        ratios.append(ratio)
        biases.append(bias_m)
        by_horizon[f"h{h}"] = {
            "model": ACTIVE_MODEL_BY_HORIZON[h],
            "n_obs": sub.height,
            "baseline_rmse": round(base, 4),
            "rolling_rmse": round(rmse, 4),
            "rmse_ratio": round(ratio, 4),
            "directional_bias_m": round(bias_m, 4),
        }

    if not by_horizon:
        raise ValueError("No realized observations in rolling residual window.")

    worst_ratio = round(max(ratios), 4)
    worst_bias = round(max(biases), 4)
    rmse_breached = worst_ratio > rmse_ratio_retrain
    bias_breached = worst_bias > bias_retrain_m

    return {
        "window_days": win_days,
        "window_start": min_target_d.isoformat(),
        "window_end": max_target_d.isoformat(),
        "rmse_ratio_retrain_threshold": rmse_ratio_retrain,
        "directional_bias_retrain_threshold_m": bias_retrain_m,
        "rolling_rmse_ratio": worst_ratio,
        "directional_bias_m": worst_bias,
        "rmse_ratio_breached": rmse_breached,
        "directional_bias_breached": bias_breached,
        "concept_drift_detected": rmse_breached or bias_breached,
        "by_horizon": by_horizon,
    }
