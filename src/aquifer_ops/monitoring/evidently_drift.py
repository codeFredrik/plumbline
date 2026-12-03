"""Seasonality-aware Evidently v0.7+ covariate and prediction drift engine."""

from __future__ import annotations

import calendar
import logging
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import mlflow
import polars as pl
import yaml
from dotenv import load_dotenv
from evidently import Report
from evidently.metrics import ValueDrift
from evidently.presets import DataDriftPreset

logger = logging.getLogger(__name__)

DEFAULT_DRIFT_CONFIG = Path("configs/drift.yaml")
DEFAULT_PANEL_PATH = Path("data/curated/panel_features.parquet")
DEFAULT_HTML_REPORT = Path("reports/latest_drift.html")
DEFAULT_MLFLOW_URI = "sqlite:///mlflow.db"


def load_drift_config(config_path: Path = DEFAULT_DRIFT_CONFIG) -> dict[str, Any]:
    """Load drift thresholds and monitored features from YAML."""
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}


def _anchor_date_in_year(year: int, ref: date) -> date:
    """Return (year, ref.month, ref.day) clamping Feb 29 to Feb 28 in non-leap years."""
    last_day = calendar.monthrange(year, ref.month)[1]
    return date(year, ref.month, min(ref.day, last_day))


def split_yoy_calendar_windows(
    df: pl.DataFrame,
    window_days: int = 30,
    current_end: date | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Split DataFrame into current 30-day window and YoY calendar-matched reference."""
    if df.is_empty():
        raise ValueError("Input DataFrame for drift windowing is empty.")

    typed = df.with_columns(pl.col("date").cast(pl.Date))
    max_d = current_end or typed["date"].max()
    assert max_d is not None
    cur_start = max_d - timedelta(days=window_days - 1)
    current_df = typed.filter((pl.col("date") >= cur_start) & (pl.col("date") <= max_d))

    min_d = typed["date"].min()
    assert min_d is not None
    ref_ranges: list[tuple[date, date]] = []
    ref_parts: list[pl.DataFrame] = []

    for yr in range(min_d.year, max_d.year + 1):
        cand_end = _anchor_date_in_year(yr, max_d)
        cand_start = cand_end - timedelta(days=window_days - 1)
        if cand_end >= cur_start:
            continue
        if cand_end < min_d:
            continue
        part = typed.filter((pl.col("date") >= cand_start) & (pl.col("date") <= cand_end))
        if not part.is_empty():
            ref_ranges.append((cand_start, cand_end))
            ref_parts.append(part)

    if not ref_parts:
        raise ValueError(
            f"No year-over-year reference windows found prior to {cur_start.isoformat()}"
        )

    reference_df = pl.concat(ref_parts, how="vertical")
    window_meta = {
        "window_days": window_days,
        "current": {"start": cur_start.isoformat(), "end": max_d.isoformat(), "rows": current_df.height},
        "reference": {
            "windows": [{"start": s.isoformat(), "end": e.isoformat()} for s, e in ref_ranges],
            "rows": reference_df.height,
        },
    }
    return current_df, reference_df, window_meta


def _score_predictions_with_champion(
    eval_df: pl.DataFrame,
    history_panel: pl.DataFrame,
    pred_col: str,
    model_name: str = "aquifer-blr-h14",
    alias: str = "champion",
) -> pl.DataFrame:
    """Score window rows using the MLflow @champion forecaster (with 60d causal history)."""
    load_dotenv()
    env_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    tracking_uri = (
        env_uri
        if env_uri and "your_dagshub_username" not in env_uri
        else DEFAULT_MLFLOW_URI
    )
    mlflow.set_tracking_uri(tracking_uri)
    pyfunc_model = mlflow.pyfunc.load_model(f"models:/{model_name}@{alias}")
    wrapped = pyfunc_model.unwrap_python_model()
    bundle = getattr(wrapped, "_bundle", None)
    if bundle is None:
        preds = pyfunc_model.predict(eval_df.to_pandas())
    else:
        forecaster = bundle["forecaster"]
        horizon = int(bundle["horizon"])
        preds = forecaster.predict(eval_df, history_panel=history_panel)[horizon]

    return eval_df.with_columns(pl.Series(name=pred_col, values=preds))


def _extract_evidently_metrics(
    report_dict: dict[str, Any],
    monitored_features: list[str],
    prediction_column: str,
) -> tuple[dict[str, float], dict[str, float], float | None]:
    """Parse per-feature PSI, per-feature Wasserstein, and prediction Wasserstein."""
    feature_psi: dict[str, float] = {}
    feature_wasserstein: dict[str, float] = {}
    prediction_wasserstein: float | None = None

    for item in report_dict.get("metrics", []):
        cfg = item.get("config", {})
        if cfg.get("type") != "evidently:metric_v2:ValueDrift":
            continue
        col = cfg.get("column")
        method = str(cfg.get("method", "")).lower()
        val = item.get("value")
        if col is None or val is None:
            continue
        val_f = round(float(val), 6)
        if col in monitored_features:
            if method == "psi":
                feature_psi[col] = val_f
            elif method == "wasserstein":
                feature_wasserstein[col] = val_f
        elif col == prediction_column and method == "wasserstein":
            prediction_wasserstein = val_f

    return feature_psi, feature_wasserstein, prediction_wasserstein


def run_evidently_drift(
    panel_df: pl.DataFrame | None = None,
    *,
    panel_path: Path = DEFAULT_PANEL_PATH,
    config_path: Path = DEFAULT_DRIFT_CONFIG,
    html_report_path: Path | None = DEFAULT_HTML_REPORT,
    current_end: date | None = None,
) -> dict[str, Any]:
    """Run YoY calendar-matched Evidently v0.7+ drift analysis on Bengaluru cohort."""
    cfg = load_drift_config(config_path)
    window_days = int(cfg["window_days"])
    psi_warning = float(cfg["psi_warning"])
    psi_retrain = float(cfg["psi_retrain"])
    pred_col = str(cfg.get("prediction_column", "pred_depth_14m"))
    pred_warn = float(cfg.get("prediction_wasserstein_warning", 0.50))
    monitored_features = [str(c) for c in cfg["monitored_features"]]

    raw_panel = panel_df if panel_df is not None else pl.read_parquet(panel_path)
    blr_panel = raw_panel.filter(pl.col("is_bengaluru") == 1).sort(["station_id", "date"])
    obs_panel = blr_panel.filter(pl.col("depth_bgl_m").is_not_null())

    cur_pl, ref_pl, window_meta = split_yoy_calendar_windows(
        obs_panel, window_days=window_days, current_end=current_end
    )

    if pred_col not in cur_pl.columns:
        cur_pl = _score_predictions_with_champion(cur_pl, blr_panel, pred_col=pred_col)
    if pred_col not in ref_pl.columns:
        ref_pl = _score_predictions_with_champion(ref_pl, blr_panel, pred_col=pred_col)

    analysis_cols = [*monitored_features, pred_col]
    cur_pd = cur_pl.select(analysis_cols).to_pandas().dropna()
    ref_pd = ref_pl.select(analysis_cols).to_pandas().dropna()

    if cur_pd.empty or ref_pd.empty:
        raise ValueError("Current or reference drift window has zero non-null rows.")

    metrics = [
        DataDriftPreset(columns=monitored_features, method="psi", threshold=psi_retrain),
        ValueDrift(column=pred_col, method="wasserstein", threshold=pred_warn),
        *[ValueDrift(column=col, method="wasserstein") for col in monitored_features],
    ]
    report = Report(metrics, include_tests=True)
    snapshot = report.run(current_data=cur_pd, reference_data=ref_pd)

    if html_report_path is not None:
        html_report_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_report_path))

    report_dict = snapshot.dict()
    feature_psi, feature_wasserstein, pred_wasserstein = _extract_evidently_metrics(
        report_dict, monitored_features=monitored_features, prediction_column=pred_col
    )

    warning_features = sorted(col for col, psi in feature_psi.items() if psi >= psi_warning)
    drifted_features = sorted(col for col, psi in feature_psi.items() if psi >= psi_retrain)
    covariate_retrain = len(drifted_features) > 0
    prediction_drift_warning = (
        pred_wasserstein is not None and pred_wasserstein >= pred_warn
    )

    return {
        "window_meta": window_meta,
        "psi_warning_threshold": psi_warning,
        "psi_retrain_threshold": psi_retrain,
        "monitored_features": monitored_features,
        "prediction_column": pred_col,
        "feature_psi": feature_psi,
        "feature_wasserstein": feature_wasserstein,
        "prediction_wasserstein": pred_wasserstein,
        "warning_features": warning_features,
        "drifted_features": drifted_features,
        "covariate_drift_retrain": covariate_retrain,
        "prediction_drift_warning": prediction_drift_warning,
        "html_report_path": str(html_report_path) if html_report_path is not None else None,
    }
