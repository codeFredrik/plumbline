"""Prefect flow for conditional continuous training and MLflow @champion promotion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from prefect import flow, get_run_logger, task

from aquifer_ops.features.panel_builder import DEFAULT_PANEL_PATH
from aquifer_ops.models.backtest import (
    DEFAULT_PREDICTIONS_PATH,
    DEFAULT_REPORT_PATH,
    run_backtest,
)
from aquifer_ops.models.inference import generate_live_forecasts
from aquifer_ops.monitoring.decision import DEFAULT_DRIFT_JSON_REPORT


@task(name="run-chronological-backtest")
def run_chronological_backtest_task(
    panel_path: Path = DEFAULT_PANEL_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
) -> dict[str, Any]:
    """Execute 4-fold chronological rolling-origin backtest and MLflow logging."""
    report = run_backtest(
        panel_path=panel_path,
        report_path=report_path,
        predictions_path=predictions_path,
    )
    get_run_logger().info("Backtest finished; MLflow runs=%s", report["mlflow"]["run_ids"])
    return report


@task(name="evaluate-promotion-gate")
def evaluate_promotion_gate_task(backtest_report: dict[str, Any]) -> dict[str, Any]:
    """Extract and log per-horizon MLflow @champion promotion verdicts."""
    gates = backtest_report["promotion_gates"]
    get_run_logger().info(
        "Promotion verdicts: %s",
        {h: {"promoted": g["promoted"], "champion": g["champion_model"]} for h, g in gates.items()},
    )
    return gates


@task(name="refresh-live-forecasts")
def refresh_live_forecasts_task() -> dict[str, Any]:
    """Regenerate active Bengaluru 7/14/30d forecasts after retraining."""
    payload = generate_live_forecasts(persist=True)
    get_run_logger().info(
        "Refreshed %d active Bengaluru forecasts (urban=%d, rural=%d)",
        payload["station_count"],
        payload["bengaluru_urban_count"],
        payload["bengaluru_rural_count"],
    )
    return payload


@flow(name="aquifer-train-promote")
def aquifer_train_promote_flow(
    force: bool = False,
    drift_report_path: Path = DEFAULT_DRIFT_JSON_REPORT,
    panel_path: Path = DEFAULT_PANEL_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
) -> dict[str, Any]:
    """Run conditional continuous training, MLflow promotion, and live forecast refresh."""
    logger = get_run_logger()
    if not force:
        if not drift_report_path.exists():
            logger.info(
                "Drift report %s missing and force=False; skipping retraining.",
                drift_report_path,
            )
            return {
                "status": "skipped",
                "retrained": False,
                "reason": f"Drift report {drift_report_path} not found and force=False.",
            }
        drift_decision = json.loads(drift_report_path.read_text(encoding="utf-8"))
        if not bool(drift_decision.get("should_retrain", False)):
            reason = (
                f"should_retrain=False (blocked={drift_decision.get('retrain_blocked_by_circuit_breaker')}); "
                f"reasons={drift_decision.get('reasons')}"
            )
            logger.info("Skipping retraining: %s", reason)
            return {
                "status": "skipped",
                "retrained": False,
                "drift_detected": drift_decision.get("drift_detected"),
                "retrain_blocked_by_circuit_breaker": drift_decision.get(
                    "retrain_blocked_by_circuit_breaker"
                ),
                "reason": reason,
            }

    backtest_report = run_chronological_backtest_task(
        panel_path=panel_path,
        report_path=report_path,
        predictions_path=predictions_path,
    )
    gates = evaluate_promotion_gate_task(backtest_report)
    forecasts = refresh_live_forecasts_task()
    return {
        "status": "completed",
        "retrained": True,
        "promotion_gates": gates,
        "forecast_station_count": forecasts["station_count"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Prefect conditional train & promote flow.")
    parser.add_argument("--force", action="store_true", help="Retrain even if should_retrain=False.")
    parser.add_argument("--drift-report", type=Path, default=DEFAULT_DRIFT_JSON_REPORT)
    args = parser.parse_args()
    result = aquifer_train_promote_flow(force=args.force, drift_report_path=args.drift_report)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
