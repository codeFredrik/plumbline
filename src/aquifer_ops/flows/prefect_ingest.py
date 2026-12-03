"""Prefect flow for telemetry/weather ingestion, validation, panel build, and forecasting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import polars as pl
from prefect import flow, get_run_logger, task

from aquifer_ops.features.panel_builder import build_panel_features
from aquifer_ops.ingest.nwdp_loader import DEFAULT_INTERIM_DIR, load_and_normalize_nwdp
from aquifer_ops.ingest.open_meteo import fetch_weather_daily
from aquifer_ops.ingest.wris_client import fetch_wris_groundwater
from aquifer_ops.models.inference import generate_live_forecasts
from aquifer_ops.validation.sensor_health import run_validation_pipeline


@task(name="fetch-telemetry")
def fetch_telemetry_task(use_cached_raw: bool = False) -> dict[str, Any]:
    """Fetch India-WRIS recent telemetry (with NWDP fallback) and normalize full Karnataka CSVs."""
    logger = get_run_logger()
    wris_meta_summary: list[dict[str, Any]] = []
    if not use_cached_raw:
        wris_df, meta_list = fetch_wris_groundwater(allow_fallback=True)
        wris_meta_summary = [
            {
                "district": m.district,
                "http_status": m.http_status,
                "api_status_code": m.api_status_code,
                "row_count": m.row_count,
                "source": m.source,
            }
            for m in meta_list
        ]
        logger.info("WRIS probe summary: %s (rows=%d)", wris_meta_summary, wris_df.height)

    clean_df, quarantine_df = load_and_normalize_nwdp(write_parquet=True)
    logger.info(
        "NWDP normalized: clean_6h=%d rows, quarantine_ingest=%d rows",
        clean_df.height,
        quarantine_df.height,
    )
    return {
        "use_cached_raw": use_cached_raw,
        "wris_meta": wris_meta_summary,
        "clean_6h_rows": clean_df.height,
        "quarantine_ingest_rows": quarantine_df.height,
    }


@task(name="fetch-weather")
def fetch_weather_task(
    use_cached_raw: bool = False,
    interim_dir: Path = DEFAULT_INTERIM_DIR,
) -> dict[str, Any]:
    """Fetch or load cached Open-Meteo daily weather across Karnataka."""
    logger = get_run_logger()
    cache_path = interim_dir / "weather_daily.parquet"
    if use_cached_raw and cache_path.exists():
        weather_df = pl.read_parquet(cache_path)
        logger.info(
            "Using cached weather_daily.parquet (%d rows, %d grid cells)",
            weather_df.height,
            weather_df.select(["grid_lat", "grid_lon"]).n_unique(),
        )
    else:
        weather_df = fetch_weather_daily(scope="karnataka", interim_dir=interim_dir, write_parquet=True)
        logger.info(
            "Fetched weather_daily (%d rows, %d grid cells)",
            weather_df.height,
            weather_df.select(["grid_lat", "grid_lon"]).n_unique(),
        )
    return {
        "weather_rows": weather_df.height,
        "grid_cells": weather_df.select(["grid_lat", "grid_lon"]).n_unique(),
    }


@task(name="validate-and-score-health")
def validate_and_score_health_task() -> dict[str, Any]:
    """Run Pandera validation, jump quarantine, sensor health scoring, and DuckDB sync."""
    logger = get_run_logger()
    result = run_validation_pipeline(persist=True)
    rep = result.report
    logger.info(
        "Validation complete: karnataka_quarantine=%d, bengaluru_quarantine=%d, "
        "bengaluru_urban_outage_pct=%.2f%%, retrain_halted=%s",
        rep["quarantine_counts"]["karnataka_wide"]["total"],
        rep["quarantine_counts"]["bengaluru"]["total"],
        rep["bengaluru_urban_outage_pct"],
        result.retrain_halted,
    )
    return rep


@task(name="build-panel")
def build_panel_task() -> dict[str, Any]:
    """Build strictly causal panel_features.parquet for non-corrupted Karnataka stations."""
    logger = get_run_logger()
    panel = build_panel_features()
    logger.info(
        "Built causal panel: rows=%d, stations=%d",
        panel.height,
        panel["station_id"].n_unique() if not panel.is_empty() else 0,
    )
    return {
        "panel_rows": panel.height,
        "panel_stations": panel["station_id"].n_unique() if not panel.is_empty() else 0,
    }


@task(name="generate-live-forecasts")
def generate_live_forecasts_task() -> dict[str, Any]:
    """Generate active 7/14/30d Bengaluru forecasts using @champion + Naive h=7."""
    logger = get_run_logger()
    payload = generate_live_forecasts(persist=True)
    logger.info(
        "Generated %d active Bengaluru forecasts (urban=%d, rural=%d)",
        payload["station_count"],
        payload["bengaluru_urban_count"],
        payload["bengaluru_rural_count"],
    )
    return payload


@flow(name="aquifer-ingest-validate")
def aquifer_ingest_validate_flow(use_cached_raw: bool = False) -> dict[str, Any]:
    """Run end-to-end ingestion, validation, panel build, and active forecast generation."""
    tel_summary = fetch_telemetry_task(use_cached_raw=use_cached_raw)
    weather_summary = fetch_weather_task(use_cached_raw=use_cached_raw)
    health_report = validate_and_score_health_task()
    panel_summary = build_panel_task()
    forecast_payload = generate_live_forecasts_task()
    return {
        "telemetry": tel_summary,
        "weather": weather_summary,
        "bengaluru_urban_outage_pct": health_report["bengaluru_urban_outage_pct"],
        "retrain_halted": health_report["retrain_halted"],
        "quarantine_counts": health_report["quarantine_counts"],
        "panel": panel_summary,
        "forecast_station_count": forecast_payload["station_count"],
        "models_used": forecast_payload["models_used"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Prefect ingest & validate flow.")
    parser.add_argument(
        "--use-cached-raw",
        action="store_true",
        help="Skip live WRIS/Open-Meteo HTTP pulls and use cached local raw/interim files.",
    )
    args = parser.parse_args()
    summary = aquifer_ingest_validate_flow(use_cached_raw=args.use_cached_raw)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
