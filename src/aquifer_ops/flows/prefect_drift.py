"""Prefect flow for seasonality-aware Evidently drift & residual monitoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from prefect import flow, get_run_logger, task

from aquifer_ops.monitoring.decision import (
    DEFAULT_DRIFT_JSON_REPORT,
    DEFAULT_SENSOR_HEALTH_REPORT,
    evaluate_retrain_decision,
)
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


@task(name="run-evidently-drift")
def run_evidently_drift_task(
    panel_path: Path = DEFAULT_PANEL_PATH,
    config_path: Path = DEFAULT_DRIFT_CONFIG,
    html_report_path: Path = DEFAULT_HTML_REPORT,
) -> dict[str, Any]:
    """Run calendar-matched YoY Evidently v0.7+ covariate and prediction drift."""
    res = run_evidently_drift(
        panel_path=panel_path,
        config_path=config_path,
        html_report_path=html_report_path,
    )
    get_run_logger().info(
        "Evidently drift complete: drifted_features=%s, pred_wasserstein=%s",
        res["drifted_features"],
        res["prediction_wasserstein"],
    )
    return res


@task(name="run-residual-tracker")
def run_residual_tracker_task(
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    backtest_report_path: Path = DEFAULT_BACKTEST_REPORT,
    config_path: Path = DEFAULT_DRIFT_CONFIG,
) -> dict[str, Any]:
    """Evaluate rolling 30-day realized RMSE ratio and directional bias."""
    res = run_residual_tracker(
        predictions_path=predictions_path,
        backtest_report_path=backtest_report_path,
        config_path=config_path,
    )
    get_run_logger().info(
        "Residual tracker complete: rolling_rmse_ratio=%.4f, directional_bias_m=%+.4f",
        res["rolling_rmse_ratio"],
        res["directional_bias_m"],
    )
    return res


@task(name="evaluate-retrain-decision")
def evaluate_retrain_decision_task(
    evidently_res: dict[str, Any],
    residual_res: dict[str, Any],
    sensor_health_path: Path = DEFAULT_SENSOR_HEALTH_REPORT,
    json_report_path: Path = DEFAULT_DRIFT_JSON_REPORT,
) -> dict[str, Any]:
    """Apply Phase 1 sensor-outage circuit breaker handshake and emit latest_drift.json."""
    health_data = json.loads(sensor_health_path.read_text(encoding="utf-8"))
    decision = evaluate_retrain_decision(
        evidently_res=evidently_res,
        residual_res=residual_res,
        sensor_health_report=health_data,
    )
    json_report_path.parent.mkdir(parents=True, exist_ok=True)
    json_report_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    get_run_logger().info(
        "Retrain decision: drift_detected=%s, should_retrain=%s, blocked=%s, reasons=%s",
        decision["drift_detected"],
        decision["should_retrain"],
        decision["retrain_blocked_by_circuit_breaker"],
        decision["reasons"],
    )
    return decision


@flow(name="aquifer-drift-monitor")
def aquifer_drift_monitor_flow(
    panel_path: Path = DEFAULT_PANEL_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    backtest_report_path: Path = DEFAULT_BACKTEST_REPORT,
    sensor_health_path: Path = DEFAULT_SENSOR_HEALTH_REPORT,
    config_path: Path = DEFAULT_DRIFT_CONFIG,
    html_report_path: Path = DEFAULT_HTML_REPORT,
    json_report_path: Path = DEFAULT_DRIFT_JSON_REPORT,
) -> dict[str, Any]:
    """Execute covariate drift, residual concept drift, and retrain decision gate."""
    evidently_res = run_evidently_drift_task(
        panel_path=panel_path,
        config_path=config_path,
        html_report_path=html_report_path,
    )
    residual_res = run_residual_tracker_task(
        predictions_path=predictions_path,
        backtest_report_path=backtest_report_path,
        config_path=config_path,
    )
    return evaluate_retrain_decision_task(
        evidently_res=evidently_res,
        residual_res=residual_res,
        sensor_health_path=sensor_health_path,
        json_report_path=json_report_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Prefect drift monitor flow.")
    parser.add_argument("--json-report", type=Path, default=DEFAULT_DRIFT_JSON_REPORT)
    parser.add_argument("--html-report", type=Path, default=DEFAULT_HTML_REPORT)
    args = parser.parse_args()
    decision = aquifer_drift_monitor_flow(
        html_report_path=args.html_report,
        json_report_path=args.json_report,
    )
    print(
        json.dumps(
            {
                "drift_detected": decision["drift_detected"],
                "should_retrain": decision["should_retrain"],
                "retrain_blocked_by_circuit_breaker": decision["retrain_blocked_by_circuit_breaker"],
                "reasons": decision["reasons"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
