"""Global causal feature store builder and chronological split purging."""

from __future__ import annotations

import argparse
import logging
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import yaml

logger = logging.getLogger(__name__)

HORIZONS: tuple[int, ...] = (7, 14, 30)
WEATHER_WINDOWS: tuple[int, ...] = (7, 14, 30, 60, 90)
LAG_DAYS: tuple[int, ...] = (1, 3, 7, 14, 30)

DEFAULT_DUCKDB_PATH = Path("data/curated/aquifer.duckdb")
DEFAULT_CURATED_DIR = Path("data/curated")
DEFAULT_STATION_CONFIG = Path("configs/stations_bengaluru.yaml")
DEFAULT_PANEL_PATH = Path("data/curated/panel_features.parquet")


def round_to_grid_step(val: float, step: float = 0.25) -> float:
    """Round a coordinate to the nearest grid step."""
    return round(round(float(val) / step) * step, 4)


def _load_bengaluru_flags(config_path: Path | None) -> tuple[set[str], set[str]]:
    """Return sets of (bengaluru_urban_station_ids, all_bengaluru_station_ids)."""
    if config_path is None or not config_path.exists():
        return set(), set()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    urban: set[str] = set()
    all_blr: set[str] = set()
    for item in cfg.get("stations", []):
        sid = str(item.get("station_id", "")).strip()
        if not sid:
            continue
        all_blr.add(sid)
        if str(item.get("district", "")).strip().lower() in {
            "bangalore urban",
            "bengaluru urban",
        }:
            urban.add(sid)
    return urban, all_blr


def load_curated_inputs(
    duckdb_path: Path = DEFAULT_DUCKDB_PATH,
    curated_dir: Path = DEFAULT_CURATED_DIR,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Load telemetry_daily, sensor_health, and weather_daily from DuckDB or Parquet."""
    if duckdb_path.exists():
        conn = duckdb.connect(str(duckdb_path), read_only=True)
        try:
            tables = {row[0] for row in conn.sql("SHOW TABLES").fetchall()}
            if {"telemetry_daily", "sensor_health", "weather_daily"}.issubset(tables):
                telemetry_daily = conn.sql("SELECT * FROM telemetry_daily").pl()
                sensor_health = conn.sql("SELECT * FROM sensor_health").pl()
                weather_daily = conn.sql("SELECT * FROM weather_daily").pl()
                return telemetry_daily, sensor_health, weather_daily
        finally:
            conn.close()

    telemetry_daily = pl.read_parquet(curated_dir / "telemetry_daily.parquet")
    sensor_health = pl.read_parquet(curated_dir / "sensor_health.parquet")
    weather_daily = pl.read_parquet(curated_dir / "weather_daily.parquet")
    return telemetry_daily, sensor_health, weather_daily


def _reindex_station_calendar(
    telemetry_daily: pl.DataFrame,
    weather_min_date: date,
) -> pl.DataFrame:
    """Reindex each non-corrupted station onto a continuous daily calendar up to its max date."""
    if telemetry_daily.is_empty():
        return telemetry_daily

    bounds = telemetry_daily.group_by("station_id").agg(
        pl.col("date").min().alias("min_d"),
        pl.col("date").max().alias("max_d"),
        pl.col("district").first().alias("district"),
        pl.col("block").first().alias("block"),
        pl.col("lat").first().alias("lat"),
        pl.col("lon").first().alias("lon"),
        pl.col("rl_msl").first().alias("rl_msl"),
    )

    calendars: list[pl.DataFrame] = []
    for row in bounds.iter_rows(named=True):
        start_d = max(row["min_d"], weather_min_date)
        end_d = row["max_d"]
        if end_d < start_d:
            continue
        date_series = pl.date_range(start_d, end_d, interval="1d", eager=True)
        n = len(date_series)
        calendars.append(
            pl.DataFrame(
                {
                    "station_id": [row["station_id"]] * n,
                    "date": date_series,
                    "district": [row["district"]] * n,
                    "block": [str(row["block"]) if row["block"] is not None else None] * n,
                    "lat": [float(row["lat"])] * n,
                    "lon": [float(row["lon"])] * n,
                    "rl_msl": [float(row["rl_msl"]) if row["rl_msl"] is not None else None] * n,
                },
                schema={
                    "station_id": pl.String,
                    "date": pl.Date,
                    "district": pl.String,
                    "block": pl.String,
                    "lat": pl.Float64,
                    "lon": pl.Float64,
                    "rl_msl": pl.Float64,
                },
            )
        )

    if not calendars:
        return pl.DataFrame()

    grid = pl.concat(calendars, how="vertical")
    obs = telemetry_daily.select(
        ["station_id", "date", "depth_bgl_m", "daily_range_m", "obs_count"]
    )
    return grid.join(obs, on=["station_id", "date"], how="left").sort(["station_id", "date"])


def _attach_weather(panel: pl.DataFrame, weather_daily: pl.DataFrame) -> pl.DataFrame:
    """Join daily weather onto panel via 0.25-deg grid with 0.1-deg fallback."""
    if panel.is_empty():
        return panel

    weather_clean = (
        weather_daily.with_columns(
            pl.col("grid_lat").round(4),
            pl.col("grid_lon").round(4),
            pl.col("date").cast(pl.Date),
        )
        .unique(subset=["grid_lat", "grid_lon", "date"], keep="first")
        .select(
            [
                "grid_lat",
                "grid_lon",
                "date",
                "precipitation_sum",
                "et0_fao_evapotranspiration",
                "temperature_2m_mean",
                "soil_moisture_28_to_100cm_mean",
            ]
        )
    )

    available_cells = {
        (float(r["grid_lat"]), float(r["grid_lon"]))
        for r in weather_clean.select(["grid_lat", "grid_lon"]).unique().iter_rows(named=True)
    }

    station_coords = panel.select(["station_id", "lat", "lon"]).unique()
    cell_map_rows: list[dict[str, Any]] = []
    for row in station_coords.iter_rows(named=True):
        lat = float(row["lat"])
        lon = float(row["lon"])
        c10 = (round_to_grid_step(lat, 0.1), round_to_grid_step(lon, 0.1))
        c50 = (round_to_grid_step(lat, 0.5), round_to_grid_step(lon, 0.5))
        c25 = (round_to_grid_step(lat, 0.25), round_to_grid_step(lon, 0.25))
        if c10 in available_cells:
            chosen = c10
        elif c50 in available_cells:
            chosen = c50
        elif c25 in available_cells:
            chosen = c25
        elif available_cells:
            chosen = min(
                available_cells,
                key=lambda c: (c[0] - lat) ** 2 + (c[1] - lon) ** 2,
            )
        else:
            chosen = c50
        cell_map_rows.append(
            {"station_id": row["station_id"], "grid_lat": chosen[0], "grid_lon": chosen[1]}
        )

    cell_map = pl.DataFrame(cell_map_rows)
    return (
        panel.join(cell_map, on="station_id", how="left")
        .join(weather_clean, on=["grid_lat", "grid_lon", "date"], how="left")
        .sort(["station_id", "date"])
    )


def build_panel_features(
    telemetry_daily: pl.DataFrame | None = None,
    sensor_health: pl.DataFrame | None = None,
    weather_daily: pl.DataFrame | None = None,
    *,
    duckdb_path: Path = DEFAULT_DUCKDB_PATH,
    curated_dir: Path = DEFAULT_CURATED_DIR,
    station_config_path: Path | None = DEFAULT_STATION_CONFIG,
    output_path: Path | None = DEFAULT_PANEL_PATH,
) -> pl.DataFrame:
    """Build strictly causal daily panel features and multi-horizon delta targets."""
    if telemetry_daily is None or sensor_health is None or weather_daily is None:
        loaded_tel, loaded_health, loaded_weather = load_curated_inputs(
            duckdb_path=duckdb_path, curated_dir=curated_dir
        )
        telemetry_daily = loaded_tel if telemetry_daily is None else telemetry_daily
        sensor_health = loaded_health if sensor_health is None else sensor_health
        weather_daily = loaded_weather if weather_daily is None else weather_daily

    healthy_ids = sensor_health.filter(pl.col("status") != "corrupted").select(["station_id"])
    filtered_tel = telemetry_daily.join(healthy_ids, on="station_id", how="semi").with_columns(
        pl.col("date").cast(pl.Date)
    )

    weather_min_date = weather_daily["date"].cast(pl.Date).min()
    if weather_min_date is None:
        raise ValueError("weather_daily contains no dates")

    panel = _reindex_station_calendar(filtered_tel, weather_min_date=weather_min_date)
    if panel.is_empty():
        return panel

    panel = _attach_weather(panel, weather_daily)

    # Track exact observation age (days_since_obs) before <=3-day input-lag forward fill.
    panel = panel.with_columns(
        pl.when(pl.col("depth_bgl_m").is_not_null())
        .then(pl.col("date"))
        .otherwise(None)
        .forward_fill()
        .over("station_id")
        .alias("_last_obs_date")
    ).with_columns(
        (pl.col("date") - pl.col("_last_obs_date")).dt.total_days().cast(pl.Int32).alias("days_since_obs"),
        pl.col("depth_bgl_m").forward_fill(limit=3).over("station_id").alias("depth_input"),
        pl.col("daily_range_m").forward_fill(limit=3).over("station_id").alias("daily_range_input"),
    ).drop("_last_obs_date")

    # Strictly causal input lags & drawdown velocities (<= t only)
    lag_exprs = [
        pl.col("depth_input").shift(lag).over("station_id").alias(f"depth_lag_{lag}")
        for lag in LAG_DAYS
    ]
    panel = panel.with_columns(lag_exprs).with_columns(
        (pl.col("depth_input") - pl.col("depth_lag_7")).alias("drawdown_vel_7"),
        (pl.col("depth_input") - pl.col("depth_lag_30")).alias("drawdown_vel_30"),
        pl.col("daily_range_input")
        .rolling_mean(window_size=7, min_samples=1)
        .over("station_id")
        .alias("daily_range_roll7"),
        (pl.col("precipitation_sum") - pl.col("et0_fao_evapotranspiration")).alias("_water_deficit"),
    )

    # Strictly causal rolling weather features up to t
    weather_exprs: list[pl.Expr] = []
    for win in WEATHER_WINDOWS:
        weather_exprs.extend(
            [
                pl.col("precipitation_sum")
                .rolling_sum(window_size=win, min_samples=win)
                .over("station_id")
                .alias(f"precip_sum_{win}"),
                pl.col("et0_fao_evapotranspiration")
                .rolling_sum(window_size=win, min_samples=win)
                .over("station_id")
                .alias(f"et0_sum_{win}"),
                pl.col("_water_deficit")
                .rolling_sum(window_size=win, min_samples=win)
                .over("station_id")
                .alias(f"water_deficit_{win}"),
            ]
        )

    weather_exprs.extend(
        [
            pl.col("temperature_2m_mean")
            .rolling_mean(window_size=14, min_samples=14)
            .over("station_id")
            .alias("temp_mean_14"),
            pl.col("soil_moisture_28_to_100cm_mean")
            .rolling_mean(window_size=14, min_samples=14)
            .over("station_id")
            .alias("soil_moisture_14"),
        ]
    )
    panel = panel.with_columns(weather_exprs).drop("_water_deficit")

    # Cyclical calendar encodings + static metadata + deterministic station_idx
    urban_ids, blr_ids = _load_bengaluru_flags(station_config_path)
    two_pi = 2.0 * math.pi
    sorted_stations = sorted(panel["station_id"].unique().to_list())
    station_idx_df = pl.DataFrame(
        {"station_id": sorted_stations, "station_idx": list(range(len(sorted_stations)))}
    )

    is_urban_expr = (
        pl.col("station_id").is_in(sorted(urban_ids))
        if urban_ids
        else pl.col("district").str.to_lowercase().is_in(["bangalore urban", "bengaluru urban"])
    )
    is_blr_expr = (
        pl.col("station_id").is_in(sorted(blr_ids))
        if blr_ids
        else pl.col("district").str.to_lowercase().str.contains("bangalore|bengaluru")
    )

    # Multi-horizon targets computed strictly from observed depth_bgl_m (never forward-filled)
    target_exprs: list[pl.Expr] = []
    for h in HORIZONS:
        target_exprs.extend(
            [
                pl.col("depth_bgl_m").shift(-h).over("station_id").alias(f"target_depth_{h}"),
                (pl.col("depth_bgl_m").shift(-h).over("station_id") - pl.col("depth_bgl_m")).alias(
                    f"delta_depth_{h}"
                ),
            ]
        )

    panel = (
        panel.join(station_idx_df, on="station_id", how="left")
        .with_columns(
            pl.col("date").dt.ordinal_day().alias("_doy"),
            is_urban_expr.cast(pl.Int8).alias("is_bengaluru_urban"),
            is_blr_expr.cast(pl.Int8).alias("is_bengaluru"),
            *target_exprs,
        )
        .with_columns(
            (pl.col("_doy") * (two_pi / 365.25)).sin().alias("sin_doy"),
            (pl.col("_doy") * (two_pi / 365.25)).cos().alias("cos_doy"),
        )
        .drop("_doy")
        .sort(["station_id", "date"])
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        panel.write_parquet(output_path)
        logger.info("Wrote %d panel rows -> %s", panel.height, output_path)

    return panel


def chronological_purged_split(
    panel: pl.DataFrame,
    cutoff_date: date,
    horizon: int,
    eval_days: int = 60,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return strictly purged (train_df, eval_df) with zero target-horizon overlap.

    Training rows satisfy ``date + horizon <= cutoff_date`` so no training target
    ``depth[t + horizon]`` leaks beyond ``cutoff_date``. Evaluation rows fall in
    ``(cutoff_date, cutoff_date + eval_days]``.
    """
    max_train_origin = cutoff_date - timedelta(days=horizon)
    eval_end = cutoff_date + timedelta(days=eval_days)
    train_df = panel.filter(pl.col("date") <= max_train_origin)
    eval_df = panel.filter((pl.col("date") > cutoff_date) & (pl.col("date") <= eval_end))
    return train_df, eval_df


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build causal panel feature store.")
    parser.add_argument("--duckdb-path", type=Path, default=DEFAULT_DUCKDB_PATH)
    parser.add_argument("--curated-dir", type=Path, default=DEFAULT_CURATED_DIR)
    parser.add_argument("--station-config", type=Path, default=DEFAULT_STATION_CONFIG)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_PANEL_PATH)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    panel = build_panel_features(
        duckdb_path=args.duckdb_path,
        curated_dir=args.curated_dir,
        station_config_path=args.station_config,
        output_path=args.output_path,
    )
    print(
        f"Panel built: rows={panel.height:,}, stations={panel['station_id'].n_unique()}, "
        f"date_range={panel['date'].min()}..{panel['date'].max()}"
    )


if __name__ == "__main__":
    main()
