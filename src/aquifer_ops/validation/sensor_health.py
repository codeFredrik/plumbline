"""Sensor health scoring, jump quarantine, daily aggregation, and curated persistence."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import yaml

from aquifer_ops.validation.pandera_schemas import (
    validate_telemetry_6h,
    validate_telemetry_daily,
    validate_weather_daily,
)

JUMP_6H_THRESHOLD_M = 5.0
JUMP_DAILY_THRESHOLD_M = 8.0
CORRUPTED_ANOMALY_RATIO_THRESHOLD = 0.25
STALE_HOURS_THRESHOLD = 72
STUCK_MIN_READINGS = 4
STUCK_STD_EPSILON_M = 1e-9
CIRCUIT_BREAKER_OUTAGE_RATIO_THRESHOLD = 0.30

QUARANTINE_AUDIT_SCHEMA: dict[str, pl.DataType] = {
    "station_id": pl.String(),
    "district": pl.String(),
    "block": pl.String(),
    "lat": pl.Float64(),
    "lon": pl.Float64(),
    "rl_msl": pl.Float64(),
    "timestamp": pl.Datetime("us"),
    "raw_depth_m": pl.Float64(),
    "depth_bgl_m": pl.Float64(),
    "quarantine_reason": pl.String(),
}

WEATHER_CORE_COLUMNS = (
    "precipitation_sum",
    "et0_fao_evapotranspiration",
    "temperature_2m_mean",
    "soil_moisture_28_to_100cm_mean",
)


@dataclass(frozen=True)
class ValidationPaths:
    """Filesystem paths for Phase 1 validation and curated persistence."""

    telemetry_6h_path: Path = Path("data/interim/telemetry_6h.parquet")
    quarantine_ingest_path: Path = Path("data/interim/quarantine_ingest.parquet")
    weather_daily_path: Path = Path("data/interim/weather_daily.parquet")
    bengaluru_config_path: Path | None = Path("configs/stations_bengaluru.yaml")
    curated_dir: Path = Path("data/curated")
    duckdb_path: Path = Path("data/curated/aquifer.duckdb")
    report_path: Path = Path("reports/phase1_sensor_health.json")


@dataclass
class SensorHealthResult:
    """Outputs produced by the Phase 1 validation and sensor health pipeline."""

    telemetry_daily: pl.DataFrame
    quarantine_jumps_6h: pl.DataFrame
    quarantine_audit: pl.DataFrame
    sensor_health: pl.DataFrame
    weather_daily: pl.DataFrame
    report: dict[str, Any]
    retrain_halted: bool


def _normalize_district(district: str | None) -> str:
    return (district or "").strip().lower()


def _is_bengaluru_urban(district: str | None) -> bool:
    return _normalize_district(district) in {"bangalore urban", "bengaluru urban"}


def _is_bengaluru_rural(district: str | None) -> bool:
    return _normalize_district(district) in {"bangalore rural", "bengaluru rural"}


def load_bengaluru_stations(config_path: Path | None) -> dict[str, dict[str, str]]:
    """Load Bengaluru station metadata from YAML if present.

    Supports list-of-dicts, ``{"stations": [...]}``, or dict-keyed-by-station mappings.
    Returns an empty dict when ``config_path`` is missing or None.
    """
    if config_path is None or not config_path.exists():
        return {}

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if raw is None:
        return {}

    records: list[dict[str, Any]] = []
    if isinstance(raw, list):
        records = [item for item in raw if isinstance(item, dict)]
    elif isinstance(raw, dict):
        if isinstance(raw.get("stations"), list):
            records = [item for item in raw["stations"] if isinstance(item, dict)]
        else:
            for key, value in raw.items():
                if isinstance(value, dict):
                    entry = dict(value)
                    entry.setdefault("station_id", str(key))
                    records.append(entry)
                elif isinstance(value, list):
                    records.extend(item for item in value if isinstance(item, dict))

    mapping: dict[str, dict[str, str]] = {}
    for rec in records:
        station_id = rec.get("station_id") or rec.get("station_name") or rec.get("station")
        if not station_id:
            continue
        sid = str(station_id)
        mapping[sid] = {
            "station_id": sid,
            "district": str(rec.get("district", "")),
            "assessment_block": str(
                rec.get("assessment_block") or rec.get("block") or ""
            ),
        }
    return mapping


def _empty_quarantine_audit_df() -> pl.DataFrame:
    return pl.DataFrame(schema=QUARANTINE_AUDIT_SCHEMA)


def _align_quarantine_df(
    df: pl.DataFrame,
    *,
    default_reason: str | None = None,
) -> pl.DataFrame:
    """Normalize a quarantine DataFrame to ``QUARANTINE_AUDIT_SCHEMA``."""
    if df.is_empty():
        return _empty_quarantine_audit_df()

    work = df
    if "timestamp" not in work.columns and "date" in work.columns:
        work = work.with_columns(pl.col("date").cast(pl.Datetime("us")).alias("timestamp"))
    if "quarantine_reason" not in work.columns and default_reason is not None:
        work = work.with_columns(pl.lit(default_reason).alias("quarantine_reason"))

    exprs: list[pl.Expr] = []
    for col_name, dtype in QUARANTINE_AUDIT_SCHEMA.items():
        if col_name in work.columns:
            exprs.append(pl.col(col_name).cast(dtype).alias(col_name))
        else:
            exprs.append(pl.lit(None, dtype=dtype).alias(col_name))
    return work.select(exprs)


def quarantine_6h_jumps(
    telemetry_6h: pl.DataFrame,
    *,
    max_jump_m: float = JUMP_6H_THRESHOLD_M,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Separate unphysical 6-hourly jumps (``abs(diff) > max_jump_m``) from clean 6h rows."""
    if telemetry_6h.is_empty():
        return telemetry_6h, _empty_quarantine_audit_df()

    ordered = (
        telemetry_6h.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
        .sort(["station_id", "timestamp"])
        .unique(subset=["station_id", "timestamp"], keep="last", maintain_order=True)
        .with_columns(
            pl.col("depth_bgl_m")
            .diff()
            .over("station_id")
            .abs()
            .alias("_jump_6h_m")
        )
    )

    is_jump = pl.col("_jump_6h_m").is_not_null() & (pl.col("_jump_6h_m") > max_jump_m)
    clean_6h = ordered.filter(~is_jump).drop("_jump_6h_m")
    jumps_6h = (
        ordered.filter(is_jump)
        .drop("_jump_6h_m")
        .with_columns(pl.lit("jump_6h_gt_5m").alias("quarantine_reason"))
    )
    return clean_6h, _align_quarantine_df(jumps_6h)


def aggregate_telemetry_daily(clean_6h: pl.DataFrame) -> pl.DataFrame:
    """Aggregate clean 6-hourly readings into daily medians, ranges, and observation counts."""
    if clean_6h.is_empty():
        return pl.DataFrame(
            schema={
                "station_id": pl.String(),
                "district": pl.String(),
                "block": pl.String(),
                "lat": pl.Float64(),
                "lon": pl.Float64(),
                "rl_msl": pl.Float64(),
                "date": pl.Date(),
                "depth_bgl_m": pl.Float64(),
                "daily_range_m": pl.Float64(),
                "obs_count": pl.Int64(),
            }
        )

    return (
        clean_6h.with_columns(pl.col("timestamp").dt.date().alias("date"))
        .group_by(["station_id", "district", "block", "lat", "lon", "rl_msl", "date"])
        .agg(
            pl.col("depth_bgl_m").median().cast(pl.Float64).alias("depth_bgl_m"),
            (pl.col("depth_bgl_m").max() - pl.col("depth_bgl_m").min())
            .cast(pl.Float64)
            .alias("daily_range_m"),
            pl.len().clip(upper_bound=4).cast(pl.Int64).alias("obs_count"),
        )
        .sort(["station_id", "date"])
    )


def quarantine_daily_jumps(
    telemetry_daily: pl.DataFrame,
    *,
    max_jump_m: float = JUMP_DAILY_THRESHOLD_M,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Quarantine daily median jumps (``abs(diff) > max_jump_m``) per station."""
    if telemetry_daily.is_empty():
        return telemetry_daily, _empty_quarantine_audit_df()

    ordered = telemetry_daily.sort(["station_id", "date"]).with_columns(
        pl.col("depth_bgl_m").diff().over("station_id").abs().alias("_jump_daily_m")
    )
    is_jump = pl.col("_jump_daily_m").is_not_null() & (
        pl.col("_jump_daily_m") > max_jump_m
    )
    clean_daily = ordered.filter(~is_jump).drop("_jump_daily_m")
    jumps_daily_raw = ordered.filter(is_jump).drop("_jump_daily_m")

    if jumps_daily_raw.is_empty():
        return clean_daily, _empty_quarantine_audit_df()

    jumps_daily = jumps_daily_raw.with_columns(
        pl.col("date").cast(pl.Datetime("us")).alias("timestamp"),
        pl.lit(None, dtype=pl.Float64).alias("raw_depth_m"),
        pl.lit("jump_daily_gt_8m").alias("quarantine_reason"),
    )
    return clean_daily, _align_quarantine_df(jumps_daily)


def prepare_active_weather(weather_daily: pl.DataFrame) -> pl.DataFrame:
    """Slice weather_daily to its active non-null boundary window and validate it."""
    if weather_daily.is_empty():
        raise ValueError("weather_daily dataset is empty.")

    work = weather_daily.with_columns(pl.col("date").cast(pl.Date))
    non_null_mask = pl.all_horizontal(
        [pl.col(col).is_not_null() for col in WEATHER_CORE_COLUMNS]
    )
    valid_dates = work.filter(non_null_mask)
    if valid_dates.is_empty():
        validate_weather_daily(work)
        return work

    min_valid_date = valid_dates["date"].min()
    max_valid_date = valid_dates["date"].max()
    active = work.filter(
        (pl.col("date") >= min_valid_date) & (pl.col("date") <= max_valid_date)
    ).sort("date")
    validate_weather_daily(active)
    return active


def _build_station_metadata(
    clean_6h: pl.DataFrame,
    quarantine_ingest: pl.DataFrame,
    quarantine_jumps_6h: pl.DataFrame,
    bengaluru_stations: dict[str, dict[str, str]],
) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for df in (clean_6h, quarantine_ingest, quarantine_jumps_6h):
        if not df.is_empty():
            frames.append(
                df.select(
                    pl.col("station_id").cast(pl.String),
                    pl.col("district").cast(pl.String),
                    pl.col("block").cast(pl.String),
                )
            )

    if bengaluru_stations:
        frames.append(
            pl.DataFrame(
                [
                    {
                        "station_id": info["station_id"],
                        "district": info["district"],
                        "block": info["assessment_block"],
                    }
                    for info in bengaluru_stations.values()
                ],
                schema={
                    "station_id": pl.String(),
                    "district": pl.String(),
                    "block": pl.String(),
                },
            )
        )

    if not frames:
        return pl.DataFrame(
            schema={
                "station_id": pl.String(),
                "district": pl.String(),
                "assessment_block": pl.String(),
            }
        )

    combined = pl.concat(frames, how="vertical").unique(
        subset=["station_id"], keep="first", maintain_order=True
    )

    if not bengaluru_stations:
        return combined.rename({"block": "assessment_block"})

    cfg_df = pl.DataFrame(
        [
            {
                "station_id": info["station_id"],
                "cfg_district": info["district"],
                "cfg_block": info["assessment_block"],
            }
            for info in bengaluru_stations.values()
        ],
        schema={
            "station_id": pl.String(),
            "cfg_district": pl.String(),
            "cfg_block": pl.String(),
        },
    )
    return (
        combined.join(cfg_df, on="station_id", how="left")
        .with_columns(
            pl.when(
                pl.col("cfg_district").is_not_null() & (pl.col("cfg_district") != "")
            )
            .then(pl.col("cfg_district"))
            .otherwise(pl.col("district"))
            .alias("district"),
            pl.when(pl.col("cfg_block").is_not_null() & (pl.col("cfg_block") != ""))
            .then(pl.col("cfg_block"))
            .otherwise(pl.col("block"))
            .alias("assessment_block"),
        )
        .select(["station_id", "district", "assessment_block"])
    )


def compute_sensor_health(
    *,
    telemetry_6h: pl.DataFrame,
    clean_6h: pl.DataFrame,
    quarantine_ingest: pl.DataFrame,
    quarantine_jumps_6h: pl.DataFrame,
    quarantine_jumps_daily: pl.DataFrame,
    bengaluru_stations: dict[str, dict[str, str]] | None = None,
) -> tuple[pl.DataFrame, bool]:
    """Score each station's latest health and evaluate the Bengaluru Urban circuit breaker."""
    max_candidates: list[datetime] = []
    for df in (telemetry_6h, clean_6h, quarantine_ingest):
        if not df.is_empty():
            ts_max = df.select(pl.col("timestamp").cast(pl.Datetime("us")).max()).item()
            if isinstance(ts_max, datetime):
                max_candidates.append(ts_max)

    if not max_candidates:
        raise ValueError("Cannot compute sensor health: no 6-hourly timestamps present.")
    dataset_max_ts = max(max_candidates)
    stale_cutoff = dataset_max_ts - timedelta(hours=STALE_HOURS_THRESHOLD)

    station_meta = _build_station_metadata(
        clean_6h,
        quarantine_ingest,
        quarantine_jumps_6h,
        bengaluru_stations or {},
    )

    if clean_6h.is_empty():
        clean_stats = pl.DataFrame(
            schema={
                "station_id": pl.String(),
                "clean_6h_count": pl.Int64(),
                "latest_valid_ts": pl.Datetime("us"),
            }
        )
        win_stats = pl.DataFrame(
            schema={
                "station_id": pl.String(),
                "rolling_72h_count": pl.Int64(),
                "rolling_72h_std_m": pl.Float64(),
            }
        )
    else:
        clean_typed = clean_6h.with_columns(
            pl.col("timestamp").cast(pl.Datetime("us"))
        )
        clean_stats = clean_typed.group_by("station_id").agg(
            pl.len().cast(pl.Int64).alias("clean_6h_count"),
            pl.col("timestamp").max().alias("latest_valid_ts"),
        )
        win_stats = (
            clean_typed.join(
                clean_stats.select(["station_id", "latest_valid_ts"]),
                on="station_id",
                how="inner",
            )
            .filter(
                (
                    pl.col("timestamp")
                    >= pl.col("latest_valid_ts") - pl.duration(hours=STALE_HOURS_THRESHOLD)
                )
                & (pl.col("timestamp") <= pl.col("latest_valid_ts"))
            )
            .group_by("station_id")
            .agg(
                pl.len().cast(pl.Int64).alias("rolling_72h_count"),
                pl.col("depth_bgl_m").std(ddof=1).cast(pl.Float64).alias("rolling_72h_std_m"),
            )
        )

    if quarantine_ingest.is_empty():
        pos_stats = pl.DataFrame(
            schema={"station_id": pl.String(), "positive_raw_anomaly_count": pl.Int64()}
        )
    else:
        pos_stats = (
            quarantine_ingest.filter(
                pl.col("quarantine_reason") == "positive_raw_anomaly"
            )
            .group_by("station_id")
            .agg(pl.len().cast(pl.Int64).alias("positive_raw_anomaly_count"))
        )

    jump_6h_stats = (
        quarantine_jumps_6h.group_by("station_id").agg(
            pl.len().cast(pl.Int64).alias("jump_6h_count")
        )
        if not quarantine_jumps_6h.is_empty()
        else pl.DataFrame(schema={"station_id": pl.String(), "jump_6h_count": pl.Int64()})
    )
    jump_daily_stats = (
        quarantine_jumps_daily.group_by("station_id").agg(
            pl.len().cast(pl.Int64).alias("jump_daily_count")
        )
        if not quarantine_jumps_daily.is_empty()
        else pl.DataFrame(schema={"station_id": pl.String(), "jump_daily_count": pl.Int64()})
    )

    health = (
        station_meta.join(clean_stats, on="station_id", how="left")
        .join(pos_stats, on="station_id", how="left")
        .join(jump_6h_stats, on="station_id", how="left")
        .join(jump_daily_stats, on="station_id", how="left")
        .join(win_stats, on="station_id", how="left")
        .with_columns(
            pl.col("clean_6h_count").fill_null(0),
            pl.col("positive_raw_anomaly_count").fill_null(0),
            pl.col("jump_6h_count").fill_null(0),
            pl.col("jump_daily_count").fill_null(0),
            pl.col("rolling_72h_count").fill_null(0),
            pl.lit(dataset_max_ts).cast(pl.Datetime("us")).alias("dataset_max_ts"),
        )
        .with_columns(
            (pl.col("clean_6h_count") + pl.col("positive_raw_anomaly_count")).alias(
                "_raw_total"
            )
        )
        .with_columns(
            pl.when(pl.col("_raw_total") > 0)
            .then(
                pl.col("positive_raw_anomaly_count").cast(pl.Float64)
                / pl.col("_raw_total").cast(pl.Float64)
            )
            .otherwise(0.0)
            .alias("positive_anomaly_ratio"),
            pl.when(pl.col("latest_valid_ts").is_not_null())
            .then(
                (
                    pl.col("dataset_max_ts") - pl.col("latest_valid_ts")
                ).dt.total_seconds().cast(pl.Float64)
                / 3600.0
            )
            .otherwise(None)
            .alias("hours_since_latest"),
        )
        .with_columns(
            pl.when(
                pl.col("positive_anomaly_ratio") > CORRUPTED_ANOMALY_RATIO_THRESHOLD
            )
            .then(pl.lit("corrupted"))
            .when(
                pl.col("latest_valid_ts").is_null()
                | (pl.col("latest_valid_ts") < pl.lit(stale_cutoff))
            )
            .then(pl.lit("stale"))
            .when(
                (pl.col("rolling_72h_count") >= STUCK_MIN_READINGS)
                & pl.col("rolling_72h_std_m").is_not_null()
                & (pl.col("rolling_72h_std_m") <= STUCK_STD_EPSILON_M)
            )
            .then(pl.lit("stuck"))
            .otherwise(pl.lit("ok"))
            .alias("status"),
            pl.col("district")
            .map_elements(_is_bengaluru_urban, return_dtype=pl.Boolean)
            .alias("is_bengaluru_urban"),
            pl.col("district")
            .map_elements(_is_bengaluru_rural, return_dtype=pl.Boolean)
            .alias("is_bengaluru_rural"),
        )
        .with_columns(
            (pl.col("is_bengaluru_urban") | pl.col("is_bengaluru_rural")).alias(
                "is_bengaluru"
            )
        )
        .drop("_raw_total")
        .sort("station_id")
    )

    urban = health.filter(pl.col("is_bengaluru_urban"))
    retrain_halted = False
    if not urban.is_empty():
        unhealthy_urban = urban.filter(
            pl.col("status").is_in(["stale", "stuck", "corrupted"])
        ).height
        retrain_halted = (
            unhealthy_urban / urban.height
        ) > CIRCUIT_BREAKER_OUTAGE_RATIO_THRESHOLD

    return health, retrain_halted


def build_quarantine_audit(
    quarantine_ingest: pl.DataFrame,
    quarantine_jumps_6h: pl.DataFrame,
    quarantine_jumps_daily: pl.DataFrame,
) -> pl.DataFrame:
    """Combine ingestion and jump quarantines into a unified audit table."""
    frames = [
        _align_quarantine_df(quarantine_ingest),
        _align_quarantine_df(quarantine_jumps_6h, default_reason="jump_6h_gt_5m"),
        _align_quarantine_df(quarantine_jumps_daily, default_reason="jump_daily_gt_8m"),
    ]
    non_empty = [frame for frame in frames if not frame.is_empty()]
    if not non_empty:
        return _empty_quarantine_audit_df()
    return pl.concat(non_empty, how="vertical").sort(
        ["station_id", "timestamp", "quarantine_reason"]
    )


def _count_by_reason(df: pl.DataFrame) -> dict[str, int]:
    if df.is_empty():
        return {}
    rows = (
        df.group_by("quarantine_reason")
        .agg(pl.len().cast(pl.Int64).alias("n"))
        .sort("quarantine_reason")
        .to_dicts()
    )
    return {str(row["quarantine_reason"]): int(row["n"]) for row in rows}


def _health_breakdown(df: pl.DataFrame, *, include_stations: bool) -> dict[str, Any]:
    statuses = ["ok", "stale", "stuck", "corrupted"]
    counts = {status: 0 for status in statuses}
    if not df.is_empty():
        grouped = df.group_by("status").agg(pl.len().cast(pl.Int64).alias("n")).to_dicts()
        for row in grouped:
            counts[str(row["status"])] = int(row["n"])

    total = df.height
    unhealthy = counts["stale"] + counts["stuck"] + counts["corrupted"]
    unhealthy_pct = round((unhealthy / total) * 100.0, 2) if total > 0 else 0.0

    payload: dict[str, Any] = {
        "total_stations": total,
        "unhealthy_count": unhealthy,
        "unhealthy_pct": unhealthy_pct,
        "status_counts": counts,
    }
    if include_stations:
        stations_list: list[dict[str, Any]] = []
        for row in df.to_dicts():
            ts_val = row.get("latest_valid_ts")
            stations_list.append(
                {
                    "station_id": row["station_id"],
                    "district": row["district"],
                    "assessment_block": row["assessment_block"],
                    "status": row["status"],
                    "clean_6h_count": int(row["clean_6h_count"]),
                    "positive_raw_anomaly_count": int(row["positive_raw_anomaly_count"]),
                    "jump_6h_count": int(row["jump_6h_count"]),
                    "jump_daily_count": int(row["jump_daily_count"]),
                    "positive_anomaly_ratio": round(
                        float(row["positive_anomaly_ratio"]), 4
                    ),
                    "latest_valid_ts": (
                        ts_val.isoformat() if isinstance(ts_val, datetime) else None
                    ),
                    "hours_since_latest": (
                        round(float(row["hours_since_latest"]), 2)
                        if row["hours_since_latest"] is not None
                        else None
                    ),
                    "rolling_72h_count": int(row["rolling_72h_count"]),
                    "rolling_72h_std_m": (
                        round(float(row["rolling_72h_std_m"]), 4)
                        if row["rolling_72h_std_m"] is not None
                        else None
                    ),
                }
            )
        payload["stations"] = stations_list
    return payload


def build_phase1_report(
    *,
    telemetry_daily: pl.DataFrame,
    quarantine_jumps_6h: pl.DataFrame,
    quarantine_audit: pl.DataFrame,
    sensor_health: pl.DataFrame,
    weather_daily: pl.DataFrame,
    retrain_halted: bool,
) -> dict[str, Any]:
    """Build the structured Phase 1 sensor health JSON summary."""
    dataset_max_ts = sensor_health["dataset_max_ts"].max()
    bengaluru_station_ids = sensor_health.filter(pl.col("is_bengaluru")).select(
        "station_id"
    )
    quarantine_blr = (
        quarantine_audit.join(bengaluru_station_ids, on="station_id", how="inner")
        if not quarantine_audit.is_empty() and not bengaluru_station_ids.is_empty()
        else _empty_quarantine_audit_df()
    )

    urban_df = sensor_health.filter(pl.col("is_bengaluru_urban"))
    rural_df = sensor_health.filter(pl.col("is_bengaluru_rural"))
    urban_breakdown = _health_breakdown(urban_df, include_stations=True)

    return {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "dataset_max_ts": (
            dataset_max_ts.isoformat() if isinstance(dataset_max_ts, datetime) else None
        ),
        "retrain_halted": retrain_halted,
        "bengaluru_urban_outage_pct": urban_breakdown["unhealthy_pct"],
        "bengaluru_urban_circuit_breaker_threshold_pct": round(
            CIRCUIT_BREAKER_OUTAGE_RATIO_THRESHOLD * 100.0, 2
        ),
        "quarantine_counts": {
            "karnataka_wide": {
                "total": quarantine_audit.height,
                "by_reason": _count_by_reason(quarantine_audit),
            },
            "bengaluru": {
                "total": quarantine_blr.height,
                "by_reason": _count_by_reason(quarantine_blr),
            },
        },
        "station_health": {
            "karnataka_wide": _health_breakdown(sensor_health, include_stations=False),
            "bengaluru_urban": urban_breakdown,
            "bengaluru_rural": _health_breakdown(rural_df, include_stations=True),
        },
        "curated_row_counts": {
            "telemetry_daily": telemetry_daily.height,
            "quarantine_jumps_6h": quarantine_jumps_6h.height,
            "quarantine_audit": quarantine_audit.height,
            "sensor_health": sensor_health.height,
            "weather_daily": weather_daily.height,
        },
    }


def persist_curated(
    *,
    paths: ValidationPaths,
    telemetry_daily: pl.DataFrame,
    quarantine_jumps_6h: pl.DataFrame,
    quarantine_audit: pl.DataFrame,
    sensor_health: pl.DataFrame,
    weather_daily: pl.DataFrame,
    report: dict[str, Any],
) -> None:
    """Persist curated tables to Parquet and DuckDB and write the Phase 1 JSON report."""
    paths.curated_dir.mkdir(parents=True, exist_ok=True)
    paths.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    paths.report_path.parent.mkdir(parents=True, exist_ok=True)

    parquet_tables = {
        "telemetry_daily": telemetry_daily,
        "quarantine_audit": quarantine_audit,
        "sensor_health": sensor_health,
        "weather_daily": weather_daily,
    }
    for table_name, df in parquet_tables.items():
        df.write_parquet(paths.curated_dir / f"{table_name}.parquet")
    quarantine_jumps_6h.write_parquet(paths.curated_dir / "quarantine_jumps.parquet")

    conn = duckdb.connect(str(paths.duckdb_path))
    try:
        for table_name, df in parquet_tables.items():
            tmp_view = f"_tmp_{table_name}"
            conn.register(tmp_view, df.to_arrow())
            conn.execute(
                f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM {tmp_view}"
            )
            conn.unregister(tmp_view)
    finally:
        conn.close()

    paths.report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def run_validation_pipeline(
    paths: ValidationPaths | None = None,
    *,
    telemetry_6h_df: pl.DataFrame | None = None,
    quarantine_ingest_df: pl.DataFrame | None = None,
    weather_daily_df: pl.DataFrame | None = None,
    bengaluru_stations: dict[str, dict[str, str]] | None = None,
    persist: bool = True,
) -> SensorHealthResult:
    """Execute Phase 1 validation, jump quarantine, health scoring, and curated persistence."""
    cfg = paths or ValidationPaths()

    t6h = (
        telemetry_6h_df
        if telemetry_6h_df is not None
        else pl.read_parquet(cfg.telemetry_6h_path)
    )
    q_ingest = (
        quarantine_ingest_df
        if quarantine_ingest_df is not None
        else (
            pl.read_parquet(cfg.quarantine_ingest_path)
            if cfg.quarantine_ingest_path.exists()
            else _empty_quarantine_audit_df()
        )
    )
    weather_raw = (
        weather_daily_df
        if weather_daily_df is not None
        else pl.read_parquet(cfg.weather_daily_path)
    )
    blr_map = (
        bengaluru_stations
        if bengaluru_stations is not None
        else load_bengaluru_stations(cfg.bengaluru_config_path)
    )

    if not t6h.is_empty():
        validate_telemetry_6h(t6h)
    weather_curated = prepare_active_weather(weather_raw)

    clean_6h, q_jumps_6h = quarantine_6h_jumps(t6h)
    daily_raw = aggregate_telemetry_daily(clean_6h)
    telemetry_daily, q_jumps_daily = quarantine_daily_jumps(daily_raw)
    if not telemetry_daily.is_empty():
        validate_telemetry_daily(telemetry_daily)

    sensor_health, retrain_halted = compute_sensor_health(
        telemetry_6h=t6h,
        clean_6h=clean_6h,
        quarantine_ingest=q_ingest,
        quarantine_jumps_6h=q_jumps_6h,
        quarantine_jumps_daily=q_jumps_daily,
        bengaluru_stations=blr_map,
    )
    quarantine_audit = build_quarantine_audit(q_ingest, q_jumps_6h, q_jumps_daily)

    report = build_phase1_report(
        telemetry_daily=telemetry_daily,
        quarantine_jumps_6h=q_jumps_6h,
        quarantine_audit=quarantine_audit,
        sensor_health=sensor_health,
        weather_daily=weather_curated,
        retrain_halted=retrain_halted,
    )

    if persist:
        persist_curated(
            paths=cfg,
            telemetry_daily=telemetry_daily,
            quarantine_jumps_6h=q_jumps_6h,
            quarantine_audit=quarantine_audit,
            sensor_health=sensor_health,
            weather_daily=weather_curated,
            report=report,
        )

    return SensorHealthResult(
        telemetry_daily=telemetry_daily,
        quarantine_jumps_6h=q_jumps_6h,
        quarantine_audit=quarantine_audit,
        sensor_health=sensor_health,
        weather_daily=weather_curated,
        report=report,
        retrain_halted=retrain_halted,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AquiferOps-BLR Phase 1 validation and sensor health scoring."
    )
    parser.add_argument(
        "--telemetry-6h",
        type=Path,
        default=ValidationPaths.telemetry_6h_path,
        help="Path to interim telemetry_6h.parquet",
    )
    parser.add_argument(
        "--quarantine-ingest",
        type=Path,
        default=ValidationPaths.quarantine_ingest_path,
        help="Path to interim quarantine_ingest.parquet",
    )
    parser.add_argument(
        "--weather-daily",
        type=Path,
        default=ValidationPaths.weather_daily_path,
        help="Path to interim weather_daily.parquet",
    )
    parser.add_argument(
        "--bengaluru-config",
        type=Path,
        default=ValidationPaths.bengaluru_config_path,
        help="Path to configs/stations_bengaluru.yaml",
    )
    parser.add_argument(
        "--curated-dir",
        type=Path,
        default=ValidationPaths.curated_dir,
        help="Output directory for curated Parquet tables",
    )
    parser.add_argument(
        "--duckdb-path",
        type=Path,
        default=ValidationPaths.duckdb_path,
        help="Output DuckDB database path",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=ValidationPaths.report_path,
        help="Output JSON report path",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for Phase 1 validation & sensor health scoring."""
    args = _parse_args()
    paths = ValidationPaths(
        telemetry_6h_path=args.telemetry_6h,
        quarantine_ingest_path=args.quarantine_ingest,
        weather_daily_path=args.weather_daily,
        bengaluru_config_path=args.bengaluru_config,
        curated_dir=args.curated_dir,
        duckdb_path=args.duckdb_path,
        report_path=args.report_path,
    )
    result = run_validation_pipeline(paths=paths, persist=True)
    print(
        json.dumps(
            {
                "retrain_halted": result.retrain_halted,
                "bengaluru_urban_outage_pct": result.report[
                    "bengaluru_urban_outage_pct"
                ],
                "curated_row_counts": result.report["curated_row_counts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
