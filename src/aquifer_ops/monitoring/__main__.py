"""CLI entrypoint for `python -m aquifer_ops.monitoring`."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from aquifer_ops.monitoring.decision import (
    DEFAULT_DRIFT_JSON_REPORT,
    DEFAULT_SENSOR_HEALTH_REPORT,
    run_monitoring_pipeline,
)
from aquifer_ops.monitoring.evidently_drift import (
    DEFAULT_DRIFT_CONFIG,
    DEFAULT_HTML_REPORT,
    DEFAULT_PANEL_PATH,
)
from aquifer_ops.monitoring.residual_tracker import (
    DEFAULT_BACKTEST_REPORT,
    DEFAULT_PREDICTIONS_PATH,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AquiferOps-BLR Phase 3 drift & retrain gate.")
    parser.add_argument("--panel-path", type=Path, default=DEFAULT_PANEL_PATH)
    parser.add_argument("--predictions-path", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument("--backtest-report", type=Path, default=DEFAULT_BACKTEST_REPORT)
    parser.add_argument("--sensor-health-report", type=Path, default=DEFAULT_SENSOR_HEALTH_REPORT)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_DRIFT_CONFIG)
    parser.add_argument("--html-report", type=Path, default=DEFAULT_HTML_REPORT)
    parser.add_argument("--json-report", type=Path, default=DEFAULT_DRIFT_JSON_REPORT)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    decision = run_monitoring_pipeline(
        panel_path=args.panel_path,
        predictions_path=args.predictions_path,
        backtest_report_path=args.backtest_report,
        sensor_health_path=args.sensor_health_report,
        config_path=args.config_path,
        html_report_path=args.html_report,
        json_report_path=args.json_report,
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
