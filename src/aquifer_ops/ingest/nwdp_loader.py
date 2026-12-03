"""NWDP CGWB 6-hourly groundwater telemetry ingestion and normalization."""

from __future__ import annotations

import argparse
import logging
import re
import ssl
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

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

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DIR = ROOT_DIR / "data" / "raw"
DEFAULT_INTERIM_DIR = ROOT_DIR / "data" / "interim"
DEFAULT_STATION_CONFIG = ROOT_DIR / "configs" / "stations_bengaluru.yaml"

NWDP_SOURCES: dict[str, dict[str, Any]] = {
    "2021_2025": {
        "filename": "gwl_tel_6_hourly_cgwb_ka_2021_2025.csv",
        "url": "https://nwdp.nwic.gov.in/dataset/3782ba15-9b12-46a8-ae44-410b1f84020e/resource/cd3f04e8-966a-41d3-9c18-f0122a2f3a50/download/gwl_tel_6_hourly_cgwb_ka_2021_2025.csv",
        "resource_page": "https://nwdp.nwic.gov.in/dataset/3782ba15-9b12-46a8-ae44-410b1f84020e/resource/cd3f04e8-966a-41d3-9c18-f0122a2f3a50",
        "resource_id": "cd3f04e8-966a-41d3-9c18-f0122a2f3a50",
        "priority": 0,
    },
    "2026_2030": {
        "filename": "gwl_tel_6_hourly_cgwb_ka_2026_2030.csv",
        "url": "https://nwdp.nwic.gov.in/dataset/3782ba15-9b12-46a8-ae44-410b1f84020e/resource/b9a76d29-078e-4551-8092-e22f0e60bb45/download/gwl_tel_6_hourly_cgwb_ka_2026_2030.csv",
        "resource_page": "https://nwdp.nwic.gov.in/dataset/3782ba15-9b12-46a8-ae44-410b1f84020e/resource/b9a76d29-078e-4551-8092-e22f0e60bb45",
        "resource_id": "b9a76d29-078e-4551-8092-e22f0e60bb45",
        "priority": 1,
    },
}

TELEMETRY_COLUMNS = [
    "station_id",
    "district",
    "block",
    "lat",
    "lon",
    "rl_msl",
    "timestamp",
    "raw_depth_m",
    "depth_bgl_m",
]

QUARANTINE_COLUMNS = [
    "station_id",
    "district",
    "block",
    "lat",
    "lon",
    "rl_msl",
    "timestamp",
    "raw_depth_m",
    "quarantine_reason",
]

TELEMETRY_SCHEMA = pa.DataFrameSchema(
    {
        "station_id": pa.Column(str, nullable=False),
        "district": pa.Column(str, nullable=True),
        "block": pa.Column(str, nullable=True),
        "lat": pa.Column(float, pa.Check.in_range(-90.0, 90.0), nullable=True),
        "lon": pa.Column(float, pa.Check.in_range(-180.0, 180.0), nullable=True),
        "rl_msl": pa.Column(float, nullable=True),
        "timestamp": pa.Column("datetime64", nullable=False),
        "raw_depth_m": pa.Column(float, pa.Check.le(0.0), nullable=False),
        "depth_bgl_m": pa.Column(float, pa.Check.in_range(0.0, 350.0), nullable=False),
    },
    strict=True,
    coerce=True,
)


def load_bengaluru_block_map(config_path: Path = DEFAULT_STATION_CONFIG) -> dict[str, str]:
    """Load station_id -> assessment_block mapping from Bengaluru station config YAML."""
    if not config_path.exists():
        logger.warning("Station config not found at %s; block mapping skipped.", config_path)
        return {}
    with config_path.open("r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh) or {}
    stations = payload.get("stations", [])
    return {
        str(item["station_id"]): str(item["assessment_block"])
        for item in stations
        if item.get("station_id") and item.get("assessment_block")
    }


def _resolve_nwdp_csv_url(client: httpx.Client, meta: dict[str, Any]) -> str:
    """Resolve CSV download URL via CKAN resource_show or resource HTML page."""
    ckan_api = f"https://nwdp.nwic.gov.in/api/3/action/resource_show?id={meta['resource_id']}"
    try:
        resp = client.get(ckan_api, timeout=30.0)
        if resp.status_code == 200:
            url = resp.json().get("result", {}).get("url")
            if isinstance(url, str) and url.strip():
                return urljoin("https://nwdp.nwic.gov.in/", url.strip())
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.debug("CKAN API lookup failed for %s: %s", meta["resource_id"], exc)

    resp = client.get(str(meta["resource_page"]), timeout=30.0)
    resp.raise_for_status()
    matches = re.findall(r'href=["\']([^"\']+\.csv[^"\']*)["\']', resp.text, flags=re.IGNORECASE)
    if matches:
        return urljoin(str(meta["resource_page"]), matches[0])
    raise RuntimeError(f"Unable to resolve NWDP CSV URL for {meta['filename']}")


@retry(
    retry=retry_if_exception_type((httpx.RequestError, httpx.HTTPStatusError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=16),
    reraise=True,
)
def _stream_download(client: httpx.Client, url: str, tmp_path: Path) -> str:
    """Stream-download URL into tmp_path and return content-type."""
    with client.stream("GET", url, timeout=180.0) as resp:
        if resp.status_code >= 500:
            resp.raise_for_status()
        content_type = resp.headers.get("content-type", "")
        if resp.status_code == 404 or "text/html" in content_type.lower():
            return content_type
        resp.raise_for_status()
        with tmp_path.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                fh.write(chunk)
        return content_type


def ensure_nwdp_csv(raw_dir: Path, meta: dict[str, Any]) -> Path:
    """Return path to cached NWDP CSV, downloading it only if missing or empty."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    target_path = raw_dir / str(meta["filename"])
    if target_path.exists() and target_path.stat().st_size > 0:
        return target_path

    logger.info("Downloading missing NWDP CSV: %s", target_path.name)
    tmp_path = target_path.with_suffix(".csv.tmp")
    ssl_ctx = ssl.create_default_context()
    with httpx.Client(
        follow_redirects=True,
        verify=ssl_ctx,
        headers={"User-Agent": "AquiferOps-BLR/0.1"},
    ) as client:
        candidate_url = str(meta["url"])
        for attempt in range(2):
            content_type = _stream_download(client, candidate_url, tmp_path)
            if attempt == 0 and (not tmp_path.exists() or "text/html" in content_type.lower()):
                if tmp_path.exists():
                    tmp_path.unlink()
                candidate_url = _resolve_nwdp_csv_url(client, meta)
                continue
            if tmp_path.exists() and tmp_path.stat().st_size > 0:
                tmp_path.replace(target_path)
                return target_path

    raise RuntimeError(f"Failed to download NWDP CSV: {meta['filename']}")


def _clean_text_col(col_name: str) -> pl.Expr:
    """Normalize placeholder strings ('-', '', 'NA', 'null') to null."""
    cleaned = pl.col(col_name).cast(pl.Utf8).str.strip_chars()
    return (
        pl.when(cleaned.is_in(["", "-", "NA", "N/A", "null", "None", "NONE"]))
        .then(None)
        .otherwise(cleaned)
    )


def _parse_acquisition_time(col_name: str) -> pl.Expr:
    """Parse NWDP 'DD-MM-YYYY HH:MM' timestamps with safe fallback formats."""
    raw = pl.col(col_name).cast(pl.Utf8).str.strip_chars()
    return pl.coalesce(
        [
            raw.str.to_datetime(format="%d-%m-%Y %H:%M", strict=False),
            raw.str.to_datetime(format="%d-%m-%Y %H:%M:%S", strict=False),
            raw.str.to_datetime(format="%Y-%m-%d %H:%M:%S", strict=False),
            raw.str.to_datetime(format="%Y-%m-%dT%H:%M:%S", strict=False),
        ]
    )


def _read_single_nwdp_csv(csv_path: Path, priority: int) -> pl.DataFrame:
    """Read and standardize columns of one NWDP 6-hourly CSV."""
    df = pl.read_csv(
        csv_path,
        infer_schema_length=10000,
        ignore_errors=True,
        schema_overrides={
            "Station": pl.Utf8,
            "District": pl.Utf8,
            "Tehsil": pl.Utf8,
            "Block": pl.Utf8,
            "Data Acquisition Time": pl.Utf8,
        },
    )

    block_expr = pl.coalesce([_clean_text_col("Block"), _clean_text_col("Tehsil")]).alias("block")

    return df.select(
        [
            pl.col("Station").cast(pl.Utf8).str.strip_chars().alias("station_id"),
            pl.col("District").cast(pl.Utf8).str.strip_chars().alias("district"),
            block_expr,
            pl.col("Latitude").cast(pl.Float64, strict=False).alias("lat"),
            pl.col("Longitude").cast(pl.Float64, strict=False).alias("lon"),
            pl.col("RL_MSL").cast(pl.Float64, strict=False).alias("rl_msl"),
            _parse_acquisition_time("Data Acquisition Time").alias("timestamp"),
            pl.col("Groundwater Level Telemetry 6 Hourly (meter)")
            .cast(pl.Float64, strict=False)
            .alias("raw_depth_m"),
            pl.lit(priority, dtype=pl.Int8).alias("_source_priority"),
        ]
    )


def normalize_nwdp_frame(
    combined_df: pl.DataFrame,
    bengaluru_block_map: dict[str, str] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Deduplicate, apply Bengaluru block mapping, quarantine anomalies, and invert sign.

    Sign normalization rule:
    - Quarantine rows where ``raw_depth_m`` is null (``null_reading``) or
      ``raw_depth_m > 0`` (``positive_raw_anomaly``) BEFORE sign inversion.
    - Convert remaining valid rows via ``depth_bgl_m = -raw_depth_m``.
    - Quarantine any converted row where ``depth_bgl_m > 350.0`` (``depth_gt_350m``).
    - Never use blind ``abs()``.
    """
    if bengaluru_block_map:
        mapping_df = pl.DataFrame(
            {
                "station_id": list(bengaluru_block_map.keys()),
                "_cfg_block": list(bengaluru_block_map.values()),
            }
        )
        combined_df = (
            combined_df.join(mapping_df, on="station_id", how="left")
            .with_columns(pl.coalesce([pl.col("_cfg_block"), pl.col("block")]).alias("block"))
            .drop("_cfg_block")
        )

    if "_source_priority" not in combined_df.columns:
        combined_df = combined_df.with_columns(pl.lit(0, dtype=pl.Int8).alias("_source_priority"))

    # Deduplicate keeping the newer 2026-2030 record (_source_priority = 1) on overlaps.
    deduped = (
        combined_df.sort(["station_id", "timestamp", "_source_priority"])
        .unique(subset=["station_id", "timestamp"], keep="last", maintain_order=True)
        .drop("_source_priority")
    )

    invalid_ts = deduped.filter(pl.col("timestamp").is_null()).with_columns(
        pl.lit("invalid_timestamp").alias("quarantine_reason")
    )
    valid_ts = deduped.filter(pl.col("timestamp").is_not_null())

    null_readings = valid_ts.filter(pl.col("raw_depth_m").is_null()).with_columns(
        pl.lit("null_reading").alias("quarantine_reason")
    )
    pos_anomalies = valid_ts.filter(
        pl.col("raw_depth_m").is_not_null() & (pl.col("raw_depth_m") > 0.0)
    ).with_columns(pl.lit("positive_raw_anomaly").alias("quarantine_reason"))

    non_positive = valid_ts.filter(
        pl.col("raw_depth_m").is_not_null() & (pl.col("raw_depth_m") <= 0.0)
    ).with_columns(
        pl.when(pl.col("raw_depth_m") == 0.0)
        .then(pl.lit(0.0, dtype=pl.Float64))
        .otherwise(-pl.col("raw_depth_m"))
        .alias("depth_bgl_m")
    )

    gt_350 = (
        non_positive.filter(pl.col("depth_bgl_m") > 350.0)
        .drop("depth_bgl_m")
        .with_columns(pl.lit("depth_gt_350m").alias("quarantine_reason"))
    )

    telemetry_df = (
        non_positive.filter(pl.col("depth_bgl_m") <= 350.0)
        .select(TELEMETRY_COLUMNS)
        .sort(["station_id", "timestamp"])
    )

    quarantine_df = (
        pl.concat(
            [
                invalid_ts.select(QUARANTINE_COLUMNS),
                null_readings.select(QUARANTINE_COLUMNS),
                pos_anomalies.select(QUARANTINE_COLUMNS),
                gt_350.select(QUARANTINE_COLUMNS),
            ],
            how="vertical_relaxed",
        )
        .sort(["station_id", "timestamp"])
    )

    if telemetry_df.height > 0:
        min_depth = float(telemetry_df["depth_bgl_m"].min())
        max_depth = float(telemetry_df["depth_bgl_m"].max())
        assert 0.0 <= min_depth and max_depth <= 350.0, (
            f"Normalized depth_bgl_m out of [0, 350] range: [{min_depth}, {max_depth}]"
        )
        TELEMETRY_SCHEMA.validate(telemetry_df.to_pandas(), lazy=False)

    return telemetry_df, quarantine_df


def load_and_normalize_nwdp(
    raw_dir: Path = DEFAULT_RAW_DIR,
    interim_dir: Path = DEFAULT_INTERIM_DIR,
    station_config_path: Path = DEFAULT_STATION_CONFIG,
    write_parquet: bool = True,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load 2021-2025 and 2026-2030 NWDP CSVs, normalize depths, and write Parquet outputs."""
    frames: list[pl.DataFrame] = []
    for key in ("2021_2025", "2026_2030"):
        meta = NWDP_SOURCES[key]
        csv_path = ensure_nwdp_csv(raw_dir, meta)
        logger.info("Reading NWDP %s CSV from %s", key, csv_path)
        frames.append(_read_single_nwdp_csv(csv_path, int(meta["priority"])))

    combined = pl.concat(frames, how="vertical_relaxed")
    block_map = load_bengaluru_block_map(station_config_path)
    telemetry_df, quarantine_df = normalize_nwdp_frame(combined, bengaluru_block_map=block_map)

    if write_parquet:
        interim_dir.mkdir(parents=True, exist_ok=True)
        telemetry_path = interim_dir / "telemetry_6h.parquet"
        quarantine_path = interim_dir / "quarantine_ingest.parquet"
        telemetry_df.write_parquet(telemetry_path)
        quarantine_df.write_parquet(quarantine_path)
        logger.info(
            "Wrote %d clean rows -> %s; %d quarantined rows -> %s",
            telemetry_df.height,
            telemetry_path,
            quarantine_df.height,
            quarantine_path,
        )

    return telemetry_df, quarantine_df


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Load and normalize NWDP 6-hourly CGWB telemetry.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--interim-dir", type=Path, default=DEFAULT_INTERIM_DIR)
    parser.add_argument("--station-config", type=Path, default=DEFAULT_STATION_CONFIG)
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
    print(
        f"NWDP ingest complete: clean_rows={telemetry_df.height:,}, "
        f"quarantined_rows={quarantine_df.height:,}, "
        f"unique_stations={telemetry_df['station_id'].n_unique()}"
    )
    if quarantine_df.height > 0:
        reason_counts = quarantine_df.group_by("quarantine_reason").len().sort("len", descending=True)
        print("Quarantine breakdown:")
        for row in reason_counts.iter_rows(named=True):
            print(f"  {row['quarantine_reason']}: {row['len']:,}")


if __name__ == "__main__":
    main()
