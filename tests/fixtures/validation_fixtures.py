"""Explicit small fixture builders for Phase 1 validation tests."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

FIXTURES_DIR = Path(__file__).resolve().parent


def make_telemetry_6h_rows(
    station_id: str,
    depths_bgl_m: list[float],
    *,
    start_ts: datetime = datetime(2026, 11, 23, 0, 0),
    step_hours: int = 6,
    district: str = "Bangalore Urban",
    block: str = "Bangalore South",
    lat: float = 12.94,
    lon: float = 77.70,
    rl_msl: float = 890.0,
) -> pl.DataFrame:
    """Build a small explicit 6-hourly telemetry Polars DataFrame."""
    rows = []
    for idx, depth in enumerate(depths_bgl_m):
        ts = start_ts + timedelta(hours=idx * step_hours)
        rows.append(
            {
                "station_id": station_id,
                "district": district,
                "block": block,
                "lat": lat,
                "lon": lon,
                "rl_msl": rl_msl,
                "timestamp": ts,
                "raw_depth_m": -float(depth),
                "depth_bgl_m": float(depth),
            }
        )
    return pl.DataFrame(rows)


def make_quarantine_ingest_rows(
    station_id: str,
    raw_values: list[float],
    *,
    start_ts: datetime = datetime(2026, 11, 25, 0, 0),
    district: str = "Bangalore Urban",
    block: str = "Bangalore East",
    lat: float = 13.02,
    lon: float = 77.76,
    rl_msl: float = 885.0,
    reason: str = "positive_raw_anomaly",
) -> pl.DataFrame:
    """Build a small explicit ingestion quarantine Polars DataFrame."""
    schema = {
        "station_id": pl.String(),
        "district": pl.String(),
        "block": pl.String(),
        "lat": pl.Float64(),
        "lon": pl.Float64(),
        "rl_msl": pl.Float64(),
        "timestamp": pl.Datetime("us"),
        "raw_depth_m": pl.Float64(),
        "quarantine_reason": pl.String(),
    }
    rows = []
    for idx, raw_val in enumerate(raw_values):
        ts = start_ts + timedelta(hours=idx * 6)
        rows.append(
            {
                "station_id": station_id,
                "district": district,
                "block": block,
                "lat": lat,
                "lon": lon,
                "rl_msl": rl_msl,
                "timestamp": ts,
                "raw_depth_m": float(raw_val),
                "quarantine_reason": reason,
            }
        )
    return pl.DataFrame(rows, schema=schema)


def make_weather_daily_df(
    dates: list[date] | None = None,
) -> pl.DataFrame:
    """Build a small explicit daily weather Polars DataFrame."""
    day_list = dates or [
        date(2026, 11, 22),
        date(2026, 11, 23),
        date(2026, 11, 24),
        date(2026, 11, 25),
    ]
    return pl.DataFrame(
        [
            {
                "grid_lat": 12.94,
                "grid_lon": 77.70,
                "date": day,
                "precipitation_sum": 2.4 if idx % 2 == 0 else 0.0,
                "et0_fao_evapotranspiration": 3.8,
                "temperature_2m_mean": 23.5,
                "soil_moisture_28_to_100cm_mean": 0.28,
                "source": "archive",
            }
            for idx, day in enumerate(day_list)
        ]
    )
