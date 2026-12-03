"""Unified drift evaluation, circuit-breaker handshake, and retrain decision gate."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from aquifer_ops.monitoring.evidently_drift import (
    DEFAULT_DRIFT_CONFIG,
    DEFAULT_HTML_REPORT,
    DEFAULT_PANEL_PATH,
    run_evidently_drift,
)
from aquifer_ops.monitoring.residual_tracker import (
    DEFAULT_BACKTEST_REPORT,
    DEFAULT_PREDICTIONS_PATH,
    run_residual_tracker,
)

DEFAULT_SENSOR_HEALTH_REPORT = Path("reports/phase1_sensor_health.json")
DEFAULT_DRIFT_JSON_REPORT = Path("reports/latest_drift.json")


def evaluate_retrain_decision(
    evidently_res: dict[str, Any],
    residual_res: dict[str, Any],
    sensor_health_report: dict[str, Any],
) -> dict[str, Any]:
    """Combine covariate drift, concept drift, and Phase 1 sensor-outage circuit breaker."""
    reasons: list[str] = []

    drifted_features = list(evidently_res.get("drifted_features", []))
    warning_features = list(evidently_res.get("warning_features", []))
    feature_psi = dict(evidently_res.get("feature_psi", {}))
    feature_wasserstein = dict(evidently_res.get("feature_wasserstein", {}))

    if evidently_res.get("covariate_drift_retrain", False):
        details = ", ".join(f"{col} (PSI={feature_psi[col]:.4f})" for col in drifted_features)
        reasons.append(
            f"Covariate drift PSI >= {evidently_res['psi_retrain_threshold']:.2f} on: {details}"
        )
    elif warning_features:
        details = ", ".join(f"{col} (PSI={feature_psi[col]:.4f})" for col in warning_features)
        reasons.append(
            f"Warning only: PSI >= {evidently_res['psi_warning_threshold']:.2f} on: {details}"
        )

    if residual_res.get("rmse_ratio_breached", False):
        reasons.append(
            f"Realized 30d RMSE ratio {residual_res['rolling_rmse_ratio']:.4f} > "
            f"{residual_res['rmse_ratio_retrain_threshold']:.2f}"
        )
    if residual_res.get("directional_bias_breached", False):
        reasons.append(
            f"Realized 30d directional bias {residual_res['directional_bias_m']:+.4f} m > "
            f"+{residual_res['directional_bias_retrain_threshold_m']:.2f} m (under-predicting drawdown)"
        )

    retrain_triggered = bool(
        evidently_res.get("covariate_drift_retrain", False)
        or residual_res.get("concept_drift_detected", False)
    )
    retrain_halted = bool(sensor_health_report.get("retrain_halted", False))
    outage_pct = sensor_health_report.get("bengaluru_urban_outage_pct")

    drift_detected = retrain_triggered
    if retrain_triggered and retrain_halted:
        should_retrain = False
        blocked = True
        reasons.append(
            f"Retrain blocked by Phase 1 sensor-outage circuit breaker "
            f"(retrain_halted=True, bengaluru_urban_outage_pct={outage_pct}% > 30.0%)"
        )
    elif retrain_triggered:
        should_retrain = True
        blocked = False
    else:
        should_retrain = False
        blocked = False
        if not reasons:
            reasons.append("No covariate or concept drift thresholds exceeded.")

    win_meta = evidently_res["window_meta"]
    raw_html_path = evidently_res.get("html_report_path")
    posix_html_path = Path(raw_html_path).as_posix() if raw_html_path else None
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "current_window": win_meta["current"],
        "reference_window": win_meta["reference"],
        "residual_window": {
            "start": residual_res["window_start"],
            "end": residual_res["window_end"],
            "window_days": residual_res["window_days"],
        },
        "drift_detected": drift_detected,
        "should_retrain": should_retrain,
        "retrain_blocked_by_circuit_breaker": blocked,
        "sensor_circuit_breaker_halted": retrain_halted,
        "bengaluru_urban_outage_pct": outage_pct,
        "reasons": reasons,
        "drifted_features": drifted_features,
        "warning_features": warning_features,
        "feature_psi": feature_psi,
        "feature_wasserstein": feature_wasserstein,
        "prediction_wasserstein": evidently_res.get("prediction_wasserstein"),
        "rolling_rmse_ratio": residual_res["rolling_rmse_ratio"],
        "directional_bias_m": residual_res["directional_bias_m"],
        "residual_by_horizon": residual_res["by_horizon"],
        "html_report_path": posix_html_path,
    }


def run_monitoring_pipeline(
    *,
    panel_df: pl.DataFrame | None = None,
    predictions_df: pl.DataFrame | None = None,
    sensor_health_report: dict[str, Any] | None = None,
    baseline_rmse: dict[int, float] | None = None,
    panel_path: Path = DEFAULT_PANEL_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    backtest_report_path: Path = DEFAULT_BACKTEST_REPORT,
    sensor_health_path: Path = DEFAULT_SENSOR_HEALTH_REPORT,
    config_path: Path = DEFAULT_DRIFT_CONFIG,
    html_report_path: Path | None = DEFAULT_HTML_REPORT,
    json_report_path: Path | None = DEFAULT_DRIFT_JSON_REPORT,
    current_end: date | None = None,
) -> dict[str, Any]:
    """Execute full Phase 3 drift + residual + circuit-breaker decision pipeline."""
    evidently_res = run_evidently_drift(
        panel_df=panel_df,
        panel_path=panel_path,
        config_path=config_path,
        html_report_path=html_report_path,
        current_end=current_end,
    )
    residual_res = run_residual_tracker(
        predictions_df=predictions_df,
        predictions_path=predictions_path,
        backtest_report_path=backtest_report_path,
        config_path=config_path,
        baseline_rmse=baseline_rmse,
    )
    health_data = (
        sensor_health_report
        if sensor_health_report is not None
        else json.loads(sensor_health_path.read_text(encoding="utf-8"))
    )

    decision = evaluate_retrain_decision(
        evidently_res=evidently_res,
        residual_res=residual_res,
        sensor_health_report=health_data,
    )
    if json_report_path is not None:
        json_report_path.parent.mkdir(parents=True, exist_ok=True)
        json_report_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return decision
