"""India-WRIS Groundwater Level REST client with NWDP Parquet/CSV fallback."""

from __future__ import annotations

import argparse
import logging
import ssl
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import polars as pl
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
    TELEMETRY_COLUMNS,
    load_and_normalize_nwdp,
    load_bengaluru_block_map,
    normalize_nwdp_frame,
)

logger = logging.getLogger(__name__)

INDIA_WRIS_GWL_URL = "https://indiawris.gov.in/Dataset/Ground Water Level"
DEFAULT_DISTRICTS: tuple[str, ...] = ("Bangalore Urban", "Bangalore Rural")
MAX_PAGE_SIZE = 1000


@dataclass(frozen=True)
class WrisQueryMetadata:
    """Metadata captured from an India-WRIS request or NWDP fallback."""

    district: str
    http_status: int | None
    api_status_code: int | None
    message: str
    row_count: int
    source: str


def _build_ssl_client(timeout_s: float = 30.0) -> httpx.Client:
    """Create an httpx.Client configured with the system SSL context."""
    return httpx.Client(
        verify=ssl.create_default_context(),
        follow_redirects=True,
        timeout=timeout_s,
        headers={"User-Agent": "AquiferOps-BLR/0.1"},
    )


@retry(
    retry=retry_if_exception_type((httpx.RequestError, httpx.HTTPStatusError)),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=2, max=16),
    reraise=True,
)
def _post_wris_page(
    client: httpx.Client,
    params: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    """Execute one POST request against India-WRIS, retrying on transport/5xx errors."""
    resp = client.post(INDIA_WRIS_GWL_URL, params=params)
    if resp.status_code >= 500:
        resp.raise_for_status()
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, dict):
        raise TypeError(f"Unexpected India-WRIS response type: {type(payload).__name__}")
    return resp.status_code, payload


def fetch_wris_district(
    district_name: str,
    start_date: date,
    end_date: date,
    state_name: str = "Karnataka",
    agency_name: str = "CGWB",
    page_size: int = MAX_PAGE_SIZE,
    max_pages: int = 50,
    client: httpx.Client | None = None,
) -> tuple[list[dict[str, Any]], WrisQueryMetadata]:
    """Fetch paginated India-WRIS GWL records for one district."""
    size = max(1, min(page_size, MAX_PAGE_SIZE))
    records: list[dict[str, Any]] = []
    last_http_status: int | None = None
    last_api_status: int | None = None
    last_message = ""

    own_client = client is None
    active_client = _build_ssl_client() if own_client else client
    try:
        for page in range(max_pages):
            params = {
                "stateName": state_name,
                "districtName": district_name,
                "agencyName": agency_name,
                "startdate": start_date.isoformat(),
                "enddate": end_date.isoformat(),
                "page": page,
                "size": size,
            }
            http_status, payload = _post_wris_page(active_client, params)
            last_http_status = http_status
            raw_status = payload.get("statusCode")
            last_api_status = int(raw_status) if isinstance(raw_status, int) else None
            last_message = str(payload.get("message") or "")
            data = payload.get("data")

            if last_api_status != 200 or not isinstance(data, list) or len(data) == 0:
                break

            records.extend(item for item in data if isinstance(item, dict))
            if len(data) < size:
                break
    finally:
        if own_client:
            active_client.close()

    meta = WrisQueryMetadata(
        district=district_name,
        http_status=last_http_status,
        api_status_code=last_api_status,
        message=last_message,
        row_count=len(records),
        source="india_wris",
    )
    return records, meta


def normalize_wris_records(
    records: list[dict[str, Any]],
    station_config_path: Path = DEFAULT_STATION_CONFIG,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Normalize raw India-WRIS JSON records with positive-anomaly quarantine."""
    if not records:
        empty_clean = pl.DataFrame(
            schema={
                "station_id": pl.Utf8,
                "district": pl.Utf8,
                "block": pl.Utf8,
                "lat": pl.Float64,
                "lon": pl.Float64,
                "rl_msl": pl.Float64,
                "timestamp": pl.Datetime,
                "raw_depth_m": pl.Float64,
                "depth_bgl_m": pl.Float64,
            }
        )
        empty_quar = empty_clean.drop("depth_bgl_m").with_columns(
            pl.lit(None, dtype=pl.Utf8).alias("quarantine_reason")
        )
        return empty_clean, empty_quar

    raw_df = pl.DataFrame(records)
    block_expr = pl.coalesce(
        [
            pl.when(pl.col("block").cast(pl.Utf8).str.strip_chars().is_in(["", "-", "NA", "null", "None"]))
            .then(None)
            .otherwise(pl.col("block").cast(pl.Utf8).str.strip_chars())
            if "block" in raw_df.columns
            else pl.lit(None, dtype=pl.Utf8),
            pl.when(pl.col("tehsil").cast(pl.Utf8).str.strip_chars().is_in(["", "-", "NA", "null", "None"]))
            .then(None)
            .otherwise(pl.col("tehsil").cast(pl.Utf8).str.strip_chars())
            if "tehsil" in raw_df.columns
            else pl.lit(None, dtype=pl.Utf8),
        ]
    ).alias("block")

    ts_raw = pl.col("dataTime").cast(pl.Utf8).str.strip_chars()
    ts_expr = pl.coalesce(
        [
            ts_raw.str.to_datetime(format="%Y-%m-%dT%H:%M:%S", strict=False),
            ts_raw.str.to_datetime(format="%Y-%m-%d %H:%M:%S", strict=False),
            ts_raw.str.to_datetime(format="%d-%m-%Y %H:%M", strict=False),
        ]
    ).alias("timestamp")

    standardized = raw_df.select(
        [
            pl.col("stationName").cast(pl.Utf8).str.strip_chars().alias("station_id"),
            pl.col("district").cast(pl.Utf8).str.strip_chars().alias("district"),
            block_expr,
            pl.col("latitude").cast(pl.Float64, strict=False).alias("lat"),
            pl.col("longitude").cast(pl.Float64, strict=False).alias("lon"),
            pl.lit(None, dtype=pl.Float64).alias("rl_msl"),
            ts_expr,
            pl.col("dataValue").cast(pl.Float64, strict=False).alias("raw_depth_m"),
        ]
    )

    block_map = load_bengaluru_block_map(station_config_path)
    return normalize_nwdp_frame(standardized, bengaluru_block_map=block_map)


def load_nwdp_fallback(
    districts: tuple[str, ...],
    start_date: date,
    end_date: date,
    interim_dir: Path = DEFAULT_INTERIM_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    station_config_path: Path = DEFAULT_STATION_CONFIG,
) -> pl.DataFrame:
    """Load normalized telemetry from telemetry_6h.parquet or raw NWDP CSVs."""
    parquet_path = interim_dir / "telemetry_6h.parquet"
    if parquet_path.exists():
        df = pl.read_parquet(parquet_path)
    else:
        df, _ = load_and_normalize_nwdp(
            raw_dir=raw_dir,
            interim_dir=interim_dir,
            station_config_path=station_config_path,
            write_parquet=True,
        )

    start_dt = datetime.combine(start_date, datetime.min.time())
    end_dt = datetime.combine(end_date, datetime.max.time())
    return (
        df.filter(
            pl.col("district").is_in(list(districts))
            & (pl.col("timestamp") >= start_dt)
            & (pl.col("timestamp") <= end_dt)
        )
        .select(TELEMETRY_COLUMNS)
        .sort(["station_id", "timestamp"])
    )


def fetch_wris_groundwater(
    districts: tuple[str, ...] = DEFAULT_DISTRICTS,
    start_date: date | None = None,
    end_date: date | None = None,
    interim_dir: Path = DEFAULT_INTERIM_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    station_config_path: Path = DEFAULT_STATION_CONFIG,
    allow_fallback: bool = True,
) -> tuple[pl.DataFrame, list[WrisQueryMetadata]]:
    """Fetch groundwater telemetry from India-WRIS with clean NWDP fallback."""
    today = datetime.now(UTC).date()
    effective_end = end_date or today
    effective_start = start_date or (effective_end - timedelta(days=30))

    all_records: list[dict[str, Any]] = []
    metadata_list: list[WrisQueryMetadata] = []

    with _build_ssl_client() as client:
        for district in districts:
            try:
                records, meta = fetch_wris_district(
                    district_name=district,
                    start_date=effective_start,
                    end_date=effective_end,
                    client=client,
                )
                all_records.extend(records)
                metadata_list.append(meta)
            except (httpx.HTTPError, OSError, ValueError, TypeError) as exc:
                logger.warning("India-WRIS request failed for %s: %s", district, exc)
                metadata_list.append(
                    WrisQueryMetadata(
                        district=district,
                        http_status=None,
                        api_status_code=None,
                        message=str(exc),
                        row_count=0,
                        source="india_wris_error",
                    )
                )

    if all_records:
        clean_df, quarantine_df = normalize_wris_records(
            all_records,
            station_config_path=station_config_path,
        )
        if quarantine_df.height > 0:
            logger.info("Quarantined %d anomalous India-WRIS rows", quarantine_df.height)
        if clean_df.height > 0:
            return clean_df, metadata_list

    if not allow_fallback:
        empty_df, _ = normalize_wris_records([], station_config_path=station_config_path)
        return empty_df, metadata_list

    logger.info(
        "India-WRIS returned 0 clean rows for %s..%s; falling back to NWDP telemetry.",
        effective_start,
        effective_end,
    )
    fallback_df = load_nwdp_fallback(
        districts=districts,
        start_date=effective_start,
        end_date=effective_end,
        interim_dir=interim_dir,
        raw_dir=raw_dir,
        station_config_path=station_config_path,
    )
    metadata_list.append(
        WrisQueryMetadata(
            district=", ".join(districts),
            http_status=None,
            api_status_code=None,
            message="Fallback to NWDP telemetry_6h.parquet",
            row_count=fallback_df.height,
            source="nwdp_fallback",
        )
    )
    return fallback_df, metadata_list


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="India-WRIS GWL API client with NWDP fallback.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a live Bangalore Urban smoke test.")
    parser.add_argument("--district", default="Bangalore Urban", help="District name for smoke test.")
    parser.add_argument("--start-date", type=date.fromisoformat, default=None)
    parser.add_argument("--end-date", type=date.fromisoformat, default=None)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args()
    today = datetime.now(UTC).date()
    end_d = args.end_date or today
    start_d = args.start_date or (end_d - timedelta(days=30))

    if args.smoke_test:
        with _build_ssl_client() as client:
            try:
                _, meta = fetch_wris_district(
                    district_name=args.district,
                    start_date=start_d,
                    end_date=end_d,
                    page_size=10,
                    max_pages=1,
                    client=client,
                )
                print(
                    f"India-WRIS smoke test ({meta.district} {start_d}..{end_d}): "
                    f"http_status={meta.http_status}, "
                    f"api_statusCode={meta.api_status_code}, "
                    f"message={meta.message!r}, "
                    f"row_count={meta.row_count}"
                )
            except (httpx.HTTPError, OSError, ValueError, TypeError) as exc:
                print(f"India-WRIS smoke test error ({args.district}): {exc}")

        fallback_df = load_nwdp_fallback(
            districts=(args.district,),
            start_date=start_d,
            end_date=end_d,
        )
        print(
            f"NWDP fallback ({args.district} {start_d}..{end_d}): "
            f"row_count={fallback_df.height:,}"
        )
        return

    df, metas = fetch_wris_groundwater(
        districts=(args.district,),
        start_date=start_d,
        end_date=end_d,
    )
    for m in metas:
        print(m)
    print(f"Returned {df.height:,} clean rows.")


if __name__ == "__main__":
    main()
