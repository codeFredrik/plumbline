"""Open-Meteo Archive, Forecast, and Historical Forecast ingestion with 0.1-deg grid caching."""

from __future__ import annotations

import argparse
import logging
import ssl
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import httpx
import pandera.pandas as pa
import polars as pl
import yaml
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from aquifer_ops.ingest.nwdp_loader import (
    DEFAULT_INTERIM_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_STATION_CONFIG,
    load_and_normalize_nwdp,
)

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

DAILY_VARIABLES: tuple[str, ...] = (
    "precipitation_sum",
    "et0_fao_evapotranspiration",
    "temperature_2m_mean",
    "soil_moisture_28_to_100cm_mean",
)

WEATHER_COLUMNS: list[str] = [
    "grid_lat",
    "grid_lon",
    "date",
    *DAILY_VARIABLES,
    "source",
]

WEATHER_SCHEMA = pa.DataFrameSchema(
    {
        "grid_lat": pa.Column(float, pa.Check.in_range(-90.0, 90.0), nullable=False),
        "grid_lon": pa.Column(float, pa.Check.in_range(-180.0, 180.0), nullable=False),
        "date": pa.Column(object, nullable=False),
        "precipitation_sum": pa.Column(float, pa.Check.ge(0.0), nullable=True),
        "et0_fao_evapotranspiration": pa.Column(float, nullable=True),
        "temperature_2m_mean": pa.Column(float, nullable=True),
        "soil_moisture_28_to_100cm_mean": pa.Column(float, nullable=True),
        "source": pa.Column(str, pa.Check.isin(["archive", "forecast", "historical_forecast"]), nullable=False),
    },
    strict=True,
    coerce=True,
)

ScopeType = Literal["bengaluru", "karnataka"]


def round_to_grid(lat: float, lon: float, step: float = 0.1) -> tuple[float, float]:
    """Cluster station coordinates onto a spatial grid of resolution ``step`` degrees."""
    grid_lat = round(round(float(lat) / step) * step, 4)
    grid_lon = round(round(float(lon) / step) * step, 4)
    return (grid_lat, grid_lon)


def get_grid_cells(
    scope: ScopeType = "bengaluru",
    station_config_path: Path = DEFAULT_STATION_CONFIG,
    interim_dir: Path = DEFAULT_INTERIM_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    curated_dir: Path = Path("data/curated"),
    grid_step: float | None = None,
) -> list[tuple[float, float]]:
    """Return sorted unique (grid_lat, grid_lon) pairs for the requested scope."""
    if scope == "bengaluru":
        step = grid_step if grid_step is not None else 0.1
        with station_config_path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        cells = {
            round_to_grid(item["lat"], item["lon"], step=step)
            for item in cfg.get("stations", [])
            if item.get("lat") is not None and item.get("lon") is not None
        }
        return sorted(cells)

    step = grid_step if grid_step is not None else 0.5
    sensor_health_path = curated_dir / "sensor_health.parquet"
    telemetry_path = interim_dir / "telemetry_6h.parquet"
    blr_cells = get_grid_cells(
        scope="bengaluru",
        station_config_path=station_config_path,
        interim_dir=interim_dir,
        raw_dir=raw_dir,
        curated_dir=curated_dir,
        grid_step=0.1,
    )
    with station_config_path.open("r", encoding="utf-8") as fh:
        blr_cfg = yaml.safe_load(fh) or {}
    blr_station_ids = {
        str(item["station_id"]) for item in blr_cfg.get("stations", []) if item.get("station_id")
    }

    if telemetry_path.exists():
        coords_df = pl.read_parquet(telemetry_path, columns=["station_id", "lat", "lon"]).drop_nulls()
        if sensor_health_path.exists():
            healthy_ids = (
                pl.read_parquet(sensor_health_path, columns=["station_id", "status"])
                .filter(pl.col("status") != "corrupted")
                .select(["station_id"])
            )
            coords_df = coords_df.join(healthy_ids, on="station_id", how="semi")
        # Keep Bengaluru on 0.1-deg grid cells and cluster the rest of Karnataka at `step` (0.5-deg).
        coords_df = coords_df.filter(~pl.col("station_id").is_in(sorted(blr_station_ids))).select(
            ["lat", "lon"]
        ).unique()
    else:
        telemetry_df, _ = load_and_normalize_nwdp(
            raw_dir=raw_dir,
            interim_dir=interim_dir,
            station_config_path=station_config_path,
            write_parquet=True,
        )
        coords_df = telemetry_df.filter(
            ~pl.col("station_id").is_in(sorted(blr_station_ids))
        ).select(["lat", "lon"]).drop_nulls()

    ka_cells = {
        round_to_grid(float(r["lat"]), float(r["lon"]), step=step)
        for r in coords_df.iter_rows(named=True)
    }
    return sorted(set(blr_cells) | ka_cells)


def _build_client(timeout_s: float = 45.0) -> httpx.Client:
    """Create an httpx.Client with system SSL context."""
    return httpx.Client(
        verify=ssl.create_default_context(),
        follow_redirects=True,
        timeout=timeout_s,
        headers={"User-Agent": "AquiferOps-BLR/0.1"},
    )


class RetryableHttpError(httpx.HTTPError):
    """Raised on HTTP 429 (minutely) or 5xx responses to trigger tenacity retry."""


class QuotaExhaustedError(RuntimeError):
    """Raised when Open-Meteo hourly/daily quota is exhausted."""


@retry(
    retry=retry_if_exception_type((httpx.RequestError, RetryableHttpError)),
    stop=stop_after_attempt(6),
    wait=wait_exponential(multiplier=4, min=15, max=65),
    reraise=True,
)
def _get_open_meteo_json(client: httpx.Client, url: str, params: dict[str, Any]) -> Any:
    """GET an Open-Meteo endpoint with exponential backoff on minutely 429/5xx."""
    resp = client.get(url, params=params)
    if resp.status_code == 429:
        body = resp.text[:200]
        retry_after = resp.headers.get("retry-after")
        if "hourly" in body.lower() or "daily" in body.lower() or (
            retry_after is not None and retry_after.isdigit() and int(retry_after) > 120
        ):
            raise QuotaExhaustedError(
                f"Open-Meteo quota exhausted (retry-after={retry_after}s): {body}"
            )
        logger.warning("Open-Meteo minutely HTTP 429 (%s); backing off before retry", body)
        raise RetryableHttpError(f"Open-Meteo HTTP 429: {body}")
    if resp.status_code >= 500:
        logger.warning("Open-Meteo HTTP %d (%s); backing off before retry", resp.status_code, resp.text[:120])
        raise RetryableHttpError(f"Open-Meteo HTTP {resp.status_code}: {resp.text[:200]}")
    resp.raise_for_status()
    return resp.json()


def _parse_open_meteo_batch(
    payload: Any,
    batch_cells: list[tuple[float, float]],
    source_label: str,
) -> list[dict[str, Any]]:
    """Parse single- or multi-coordinate Open-Meteo daily payload into row dicts."""
    items = payload if isinstance(payload, list) else [payload]
    if len(items) != len(batch_cells):
        raise ValueError(
            f"Expected {len(batch_cells)} Open-Meteo location payloads, got {len(items)}"
        )

    rows: list[dict[str, Any]] = []
    for (grid_lat, grid_lon), loc_payload in zip(batch_cells, items, strict=True):
        daily = loc_payload.get("daily", {})
        dates = daily.get("time", [])
        var_arrays = {var: daily.get(var, [None] * len(dates)) for var in DAILY_VARIABLES}
        for idx, day_str in enumerate(dates):
            row: dict[str, Any] = {
                "grid_lat": grid_lat,
                "grid_lon": grid_lon,
                "date": date.fromisoformat(day_str),
                "source": source_label,
            }
            for var in DAILY_VARIABLES:
                val = var_arrays[var][idx] if idx < len(var_arrays[var]) else None
                row[var] = float(val) if val is not None else None
            rows.append(row)
    return rows


def _empty_weather_df() -> pl.DataFrame:
    """Return an empty weather_daily DataFrame with canonical schema."""
    return pl.DataFrame(
        schema={
            "grid_lat": pl.Float64,
            "grid_lon": pl.Float64,
            "date": pl.Date,
            "precipitation_sum": pl.Float64,
            "et0_fao_evapotranspiration": pl.Float64,
            "temperature_2m_mean": pl.Float64,
            "soil_moisture_28_to_100cm_mean": pl.Float64,
            "source": pl.Utf8,
        }
    )


def _fetch_batched_endpoint(
    client: httpx.Client,
    url: str,
    grid_cells: list[tuple[float, float]],
    base_params: dict[str, Any],
    source_label: str,
    batch_size: int = 25,
    pause_seconds: float = 0.4,
    on_batch: Any = None,
) -> pl.DataFrame:
    """Fetch an Open-Meteo daily endpoint in polite coordinate batches."""
    if not grid_cells:
        return _empty_weather_df()

    all_rows: list[dict[str, Any]] = []
    for start_idx in range(0, len(grid_cells), batch_size):
        batch = grid_cells[start_idx : start_idx + batch_size]
        params = {
            **base_params,
            "latitude": ",".join(f"{lat:.2f}" for lat, _ in batch),
            "longitude": ",".join(f"{lon:.2f}" for _, lon in batch),
            "daily": ",".join(DAILY_VARIABLES),
            "timezone": "Asia/Kolkata",
        }
        payload = _get_open_meteo_json(client, url, params)
        batch_rows = _parse_open_meteo_batch(payload, batch, source_label)
        all_rows.extend(batch_rows)
        if on_batch is not None and batch_rows:
            on_batch(pl.DataFrame(batch_rows).select(WEATHER_COLUMNS))
        if start_idx + batch_size < len(grid_cells) and pause_seconds > 0:
            time.sleep(pause_seconds)

    if not all_rows:
        return _empty_weather_df()
    return pl.DataFrame(all_rows).select(WEATHER_COLUMNS)


def fetch_archive_daily(
    grid_cells: list[tuple[float, float]],
    start_date: date,
    end_date: date,
    client: httpx.Client | None = None,
    batch_size: int = 25,
    pause_seconds: float = 0.4,
    on_batch: Any = None,
) -> pl.DataFrame:
    """Fetch ERA5-Land daily archive rows from Open-Meteo Archive API."""
    if end_date < start_date or not grid_cells:
        return _empty_weather_df()

    own_client = client is None
    active_client = _build_client() if own_client else client
    try:
        return _fetch_batched_endpoint(
            client=active_client,
            url=ARCHIVE_URL,
            grid_cells=grid_cells,
            base_params={
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
            },
            source_label="archive",
            batch_size=batch_size,
            pause_seconds=pause_seconds,
            on_batch=on_batch,
        )
    finally:
        if own_client:
            active_client.close()


def fetch_forecast_daily(
    grid_cells: list[tuple[float, float]],
    past_days: int = 7,
    forecast_days: int = 16,
    client: httpx.Client | None = None,
    batch_size: int = 25,
    pause_seconds: float = 0.4,
) -> pl.DataFrame:
    """Fetch recent lag + 16-day forecast daily rows from Open-Meteo Forecast API."""
    if not grid_cells:
        return _empty_weather_df()

    own_client = client is None
    active_client = _build_client() if own_client else client
    try:
        return _fetch_batched_endpoint(
            client=active_client,
            url=FORECAST_URL,
            grid_cells=grid_cells,
            base_params={
                "past_days": past_days,
                "forecast_days": forecast_days,
            },
            source_label="forecast",
            batch_size=batch_size,
            pause_seconds=pause_seconds,
        )
    finally:
        if own_client:
            active_client.close()


def fetch_historical_forecast_daily(
    grid_cells: list[tuple[float, float]],
    start_date: date,
    end_date: date,
    client: httpx.Client | None = None,
    batch_size: int = 25,
) -> pl.DataFrame:
    """Fetch archived NWP forecast runs for leak-free Phase 2 backtesting."""
    if end_date < start_date or not grid_cells:
        return _empty_weather_df()

    own_client = client is None
    active_client = _build_client() if own_client else client
    try:
        return _fetch_batched_endpoint(
            client=active_client,
            url=HISTORICAL_FORECAST_URL,
            grid_cells=grid_cells,
            base_params={
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
            },
            source_label="historical_forecast",
            batch_size=batch_size,
        )
    finally:
        if own_client:
            active_client.close()


def stitch_archive_and_forecast(
    archive_df: pl.DataFrame,
    forecast_df: pl.DataFrame,
    archive_cutoff: date,
) -> pl.DataFrame:
    """Stitch Archive and Forecast frames, deduplicating on (grid_lat, grid_lon, date).

    Archive rows are preferred on or before ``archive_cutoff`` (``today - 6 days``);
    Forecast rows cover the recent 5-day ERA5 lag and 16-day forecast horizon.
    Trailing forecast nulls on ``soil_moisture_28_to_100cm_mean`` (observed on
    far-horizon day 16) are forward-filled per grid cell after stitching.
    """
    combined = pl.concat([archive_df, forecast_df], how="vertical_relaxed")
    if combined.height == 0:
        return _empty_weather_df()

    # Priority: on/before archive_cutoff prefer 'archive' (1 > 0); after cutoff prefer 'forecast' (1 > 0).
    prioritized = combined.with_columns(
        pl.when(pl.col("date") <= archive_cutoff)
        .then(pl.when(pl.col("source") == "archive").then(1).otherwise(0))
        .otherwise(pl.when(pl.col("source") == "forecast").then(1).otherwise(0))
        .alias("_priority")
    )

    stitched = (
        prioritized.sort(["grid_lat", "grid_lon", "date", "_priority"])
        .unique(subset=["grid_lat", "grid_lon", "date"], keep="last", maintain_order=True)
        .drop("_priority")
        .sort(["grid_lat", "grid_lon", "date"])
    )

    null_soil_before = int(stitched["soil_moisture_28_to_100cm_mean"].null_count())
    if null_soil_before > 0:
        # Forecast API frequently leaves day-16 soil_moisture_28_to_100cm_mean null;
        # forward-fill only forecast rows within each grid cell.
        stitched = stitched.with_columns(
            pl.when(pl.col("source") == "forecast")
            .then(
                pl.col("soil_moisture_28_to_100cm_mean")
                .forward_fill()
                .over(["grid_lat", "grid_lon"])
            )
            .otherwise(pl.col("soil_moisture_28_to_100cm_mean"))
            .alias("soil_moisture_28_to_100cm_mean")
        )
        null_soil_after = int(stitched["soil_moisture_28_to_100cm_mean"].null_count())
        logger.info(
            "Forward-filled %d trailing forecast nulls on soil_moisture_28_to_100cm_mean",
            null_soil_before - null_soil_after,
        )

    return stitched.select(WEATHER_COLUMNS)


def _flush_cache_batch(cache_path: Path, new_batch: pl.DataFrame) -> None:
    """Incrementally persist completed weather batches to cache_path."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        existing = pl.read_parquet(cache_path)
        merged = (
            pl.concat([existing, new_batch], how="vertical_relaxed")
            .unique(subset=["grid_lat", "grid_lon", "date", "source"], keep="last")
            .sort(["grid_lat", "grid_lon", "date"])
        )
    else:
        merged = new_batch.sort(["grid_lat", "grid_lon", "date"])
    merged.write_parquet(cache_path)


def _fetch_incremental_archive(
    client: httpx.Client,
    grid_cells: list[tuple[float, float]],
    cached_df: pl.DataFrame | None,
    start_date: date,
    archive_end: date,
    pause_seconds: float = 0.4,
    cache_path: Path | None = None,
) -> pl.DataFrame:
    """Fetch only missing Archive cells/dates relative to cached weather_daily.parquet."""
    batch_cb = (lambda b: _flush_cache_batch(cache_path, b)) if cache_path is not None else None
    if cached_df is None or cached_df.height == 0:
        return fetch_archive_daily(
            grid_cells,
            start_date,
            archive_end,
            client=client,
            pause_seconds=pause_seconds,
            on_batch=batch_cb,
        )

    cached_archive = cached_df.filter(
        (pl.col("source") == "archive")
        & (pl.col("date") >= start_date)
        & (pl.col("date") <= archive_end)
    )
    if cached_archive.height == 0:
        return fetch_archive_daily(
            grid_cells,
            start_date,
            archive_end,
            client=client,
            pause_seconds=pause_seconds,
            on_batch=batch_cb,
        )

    coverage = cached_archive.group_by(["grid_lat", "grid_lon"]).agg(
        pl.col("date").min().alias("min_d"),
        pl.col("date").max().alias("max_d"),
    )
    cov_map = {
        (float(r["grid_lat"]), float(r["grid_lon"])): (r["min_d"], r["max_d"])
        for r in coverage.iter_rows(named=True)
    }

    missing_full_cells: list[tuple[float, float]] = []
    tail_groups: dict[date, list[tuple[float, float]]] = {}
    for cell in grid_cells:
        if cell not in cov_map or cov_map[cell][0] > start_date:
            missing_full_cells.append(cell)
        else:
            _, max_d = cov_map[cell]
            if max_d < archive_end:
                tail_start = max_d + timedelta(days=1)
                tail_groups.setdefault(tail_start, []).append(cell)

    parts: list[pl.DataFrame] = [cached_archive]
    if missing_full_cells:
        logger.info("Fetching full Archive for %d uncached grid cells.", len(missing_full_cells))
        parts.append(
            fetch_archive_daily(
                missing_full_cells,
                start_date,
                archive_end,
                client=client,
                pause_seconds=pause_seconds,
                on_batch=batch_cb,
            )
        )
    for tail_start, cells in sorted(tail_groups.items()):
        logger.info("Fetching incremental Archive %s..%s for %d grid cells.", tail_start, archive_end, len(cells))
        parts.append(
            fetch_archive_daily(
                cells,
                tail_start,
                archive_end,
                client=client,
                pause_seconds=pause_seconds,
                on_batch=batch_cb,
            )
        )

    return pl.concat(parts, how="vertical_relaxed")


def fetch_weather_daily(
    scope: ScopeType = "bengaluru",
    start_date: date = date(2023, 1, 1),
    interim_dir: Path = DEFAULT_INTERIM_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    station_config_path: Path = DEFAULT_STATION_CONFIG,
    curated_dir: Path = Path("data/curated"),
    grid_step: float | None = None,
    force_refresh: bool = False,
    write_parquet: bool = True,
) -> pl.DataFrame:
    """Fetch, stitch, validate, and cache daily weather for Bengaluru or Karnataka."""
    grid_cells = get_grid_cells(
        scope=scope,
        station_config_path=station_config_path,
        interim_dir=interim_dir,
        raw_dir=raw_dir,
        curated_dir=curated_dir,
        grid_step=grid_step,
    )
    today_ist = datetime.now(IST).date()
    archive_end = today_ist - timedelta(days=6)

    cache_path = interim_dir / "weather_daily.parquet"
    cached_df: pl.DataFrame | None = None
    if cache_path.exists() and not force_refresh:
        cached_df = pl.read_parquet(cache_path)

    with _build_client() as client:
        archive_df = _fetch_incremental_archive(
            client=client,
            grid_cells=grid_cells,
            cached_df=cached_df,
            start_date=start_date,
            archive_end=archive_end,
            pause_seconds=4.0 if scope == "karnataka" else 0.4,
            cache_path=cache_path if write_parquet else None,
        )
        forecast_df = fetch_forecast_daily(
            grid_cells=grid_cells,
            past_days=7,
            forecast_days=16,
            client=client,
            pause_seconds=2.0 if scope == "karnataka" else 0.4,
        )

    target_df = stitch_archive_and_forecast(archive_df, forecast_df, archive_cutoff=archive_end)

    # Preserve previously cached grid cells outside the current scope if running bengaluru after karnataka.
    if cached_df is not None and cached_df.height > 0:
        target_keys = target_df.select(["grid_lat", "grid_lon"]).unique()
        untouched = cached_df.join(target_keys, on=["grid_lat", "grid_lon"], how="anti")
        if untouched.height > 0:
            target_df = pl.concat([untouched, target_df], how="vertical_relaxed").sort(
                ["grid_lat", "grid_lon", "date"]
            )

    if target_df.height > 0:
        WEATHER_SCHEMA.validate(target_df.to_pandas(), lazy=False)

    if write_parquet:
        interim_dir.mkdir(parents=True, exist_ok=True)
        target_df.write_parquet(cache_path)
        logger.info("Wrote %d weather rows -> %s", target_df.height, cache_path)
        if scope == "karnataka":
            import duckdb

            curated_dir.mkdir(parents=True, exist_ok=True)
            curated_weather_path = curated_dir / "weather_daily.parquet"
            target_df.write_parquet(curated_weather_path)
            duckdb_path = curated_dir / "aquifer.duckdb"
            conn = duckdb.connect(str(duckdb_path))
            try:
                conn.register("_tmp_weather", target_df.to_arrow())
                conn.execute("CREATE OR REPLACE TABLE weather_daily AS SELECT * FROM _tmp_weather")
                conn.unregister("_tmp_weather")
            finally:
                conn.close()
            logger.info("Synced %d weather rows -> %s and DuckDB", target_df.height, curated_weather_path)

    return target_df


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest Open-Meteo Archive + Forecast daily weather.")
    parser.add_argument(
        "--scope",
        choices=("bengaluru", "karnataka"),
        default="bengaluru",
        help="Grid cell scope to ingest (default: bengaluru).",
    )
    parser.add_argument("--start-date", type=date.fromisoformat, default=date(2023, 1, 1))
    parser.add_argument("--interim-dir", type=Path, default=DEFAULT_INTERIM_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--station-config", type=Path, default=DEFAULT_STATION_CONFIG)
    parser.add_argument("--grid-step", type=float, default=None, help="Optional spatial grid step in degrees.")
    parser.add_argument("--force", action="store_true", help="Ignore existing weather_daily.parquet cache.")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args()
    df = fetch_weather_daily(
        scope=args.scope,
        start_date=args.start_date,
        interim_dir=args.interim_dir,
        raw_dir=args.raw_dir,
        station_config_path=args.station_config,
        grid_step=args.grid_step,
        force_refresh=args.force,
        write_parquet=True,
    )
    print(
        f"Open-Meteo ingest complete ({args.scope}): rows={df.height:,}, "
        f"grid_cells={df.select(['grid_lat', 'grid_lon']).n_unique()}, "
        f"date_range={df['date'].min()}..{df['date'].max()}"
    )
    print(df.group_by("source").len().sort("source"))


if __name__ == "__main__":
    main()
