"""Causal feature store and leakage-free panel builder for AquiferOps-BLR."""

from __future__ import annotations

from typing import Any

__all__ = ["HORIZONS", "build_panel_features", "chronological_purged_split"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from aquifer_ops.features import panel_builder

        return getattr(panel_builder, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
