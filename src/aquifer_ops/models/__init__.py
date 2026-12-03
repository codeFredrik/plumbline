"""Forecasting models, backtesting, and MLflow registry gating for AquiferOps-BLR."""

from __future__ import annotations

from typing import Any

__all__ = [
    "LSTMDeltaForecaster",
    "LightGBMDeltaForecaster",
    "SeasonalNaiveForecaster",
]


def __getattr__(name: str) -> Any:
    if name == "LightGBMDeltaForecaster":
        from aquifer_ops.models.lgbm_delta import LightGBMDeltaForecaster

        return LightGBMDeltaForecaster
    if name == "LSTMDeltaForecaster":
        from aquifer_ops.models.lstm_torch import LSTMDeltaForecaster

        return LSTMDeltaForecaster
    if name == "SeasonalNaiveForecaster":
        from aquifer_ops.models.naive import SeasonalNaiveForecaster

        return SeasonalNaiveForecaster
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
