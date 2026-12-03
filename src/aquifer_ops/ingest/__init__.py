"""Ingestion package for AquiferOps-BLR."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "WrisQueryMetadata": ("aquifer_ops.ingest.wris_client", "WrisQueryMetadata"),
    "fetch_archive_daily": ("aquifer_ops.ingest.open_meteo", "fetch_archive_daily"),
    "fetch_forecast_daily": ("aquifer_ops.ingest.open_meteo", "fetch_forecast_daily"),
    "fetch_historical_forecast_daily": (
        "aquifer_ops.ingest.open_meteo",
        "fetch_historical_forecast_daily",
    ),
    "fetch_weather_daily": ("aquifer_ops.ingest.open_meteo", "fetch_weather_daily"),
    "fetch_wris_district": ("aquifer_ops.ingest.wris_client", "fetch_wris_district"),
    "fetch_wris_groundwater": ("aquifer_ops.ingest.wris_client", "fetch_wris_groundwater"),
    "get_grid_cells": ("aquifer_ops.ingest.open_meteo", "get_grid_cells"),
    "load_and_normalize_nwdp": ("aquifer_ops.ingest.nwdp_loader", "load_and_normalize_nwdp"),
    "load_bengaluru_block_map": ("aquifer_ops.ingest.nwdp_loader", "load_bengaluru_block_map"),
    "normalize_nwdp_frame": ("aquifer_ops.ingest.nwdp_loader", "normalize_nwdp_frame"),
    "normalize_wris_records": ("aquifer_ops.ingest.wris_client", "normalize_wris_records"),
    "stitch_archive_and_forecast": (
        "aquifer_ops.ingest.open_meteo",
        "stitch_archive_and_forecast",
    ),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        return getattr(import_module(module_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
