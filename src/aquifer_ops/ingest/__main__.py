"""CLI entrypoint for AquiferOps-BLR DVC `ingest` stage."""

from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

from aquifer_ops.ingest.nwdp_loader import (
    DEFAULT_INTERIM_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_STATION_CONFIG,
    load_and_normalize_nwdp,
)
from aquifer_ops.ingest.open_meteo import fetch_weather_daily


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run AquiferOps-BLR ingestion (NWDP telemetry + Open-Meteo weather)."
    )
    parser.add_argument(
        "--scope",
        choices=("bengaluru", "karnataka"),
        default="bengaluru",
        help="Weather grid cell scope (default: bengaluru).",
    )
    parser.add_argument("--start-date", type=date.fromisoformat, default=date(2023, 1, 1))
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--interim-dir", type=Path, default=DEFAULT_INTERIM_DIR)
    parser.add_argument("--station-config", type=Path, default=DEFAULT_STATION_CONFIG)
    parser.add_argument("--force-weather", action="store_true")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args()

    telemetry_df, quarantine_df = load_and_normalize_nwdp(
        raw_dir=args.raw_dir,
        interim_dir=args.interim_dir,
        station_config_path=args.station_config,
        write_parquet=True,
    )
    weather_df = fetch_weather_daily(
        scope=args.scope,
        start_date=args.start_date,
        interim_dir=args.interim_dir,
        raw_dir=args.raw_dir,
        station_config_path=args.station_config,
        force_refresh=args.force_weather,
        write_parquet=True,
    )

    print(
        f"Ingest complete: telemetry_clean={telemetry_df.height:,}, "
        f"quarantined={quarantine_df.height:,}, "
        f"weather_rows={weather_df.height:,}, "
        f"weather_cells={weather_df.select(['grid_lat', 'grid_lon']).n_unique()}"
    )


if __name__ == "__main__":
    main()
