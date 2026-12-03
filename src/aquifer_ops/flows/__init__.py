"""Prefect 3 orchestration flows for AquiferOps-BLR."""

from __future__ import annotations

from typing import Any

__all__ = [
    "aquifer_drift_monitor_flow",
    "aquifer_ingest_validate_flow",
    "aquifer_train_promote_flow",
]


def __getattr__(name: str) -> Any:
    if name == "aquifer_ingest_validate_flow":
        from aquifer_ops.flows.prefect_ingest import aquifer_ingest_validate_flow

        return aquifer_ingest_validate_flow
    if name == "aquifer_drift_monitor_flow":
        from aquifer_ops.flows.prefect_drift import aquifer_drift_monitor_flow

        return aquifer_drift_monitor_flow
    if name == "aquifer_train_promote_flow":
        from aquifer_ops.flows.prefect_train_promote import aquifer_train_promote_flow

        return aquifer_train_promote_flow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
