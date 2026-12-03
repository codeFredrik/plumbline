"""Seasonality-aware drift detection, residual tracking, and retrain decision gate."""

from __future__ import annotations

from typing import Any

__all__ = ["run_evidently_drift", "run_monitoring_pipeline", "run_residual_tracker"]


def __getattr__(name: str) -> Any:
    if name == "run_evidently_drift":
        from aquifer_ops.monitoring.evidently_drift import run_evidently_drift

        return run_evidently_drift
    if name == "run_residual_tracker":
        from aquifer_ops.monitoring.residual_tracker import run_residual_tracker

        return run_residual_tracker
    if name == "run_monitoring_pipeline":
        from aquifer_ops.monitoring.decision import run_monitoring_pipeline

        return run_monitoring_pipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
