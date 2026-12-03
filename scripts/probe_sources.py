"""Phase 0 Live Data Probe & Schema Lock for AquiferOps-BLR.

Empirically verifies:
(a) NWDP Karnataka 6-Hourly CGWB Telemetry CSVs (2021-2025 and 2026-2030)
(b) India-WRIS Public REST API (Swagger/OpenAPI discovery + 1 live test request)
(c) Open-Meteo Archive + Forecast API for Adugodi (lat=12.94, lon=77.70)

Outputs a compact JSON report to reports/phase0_probe.json and prints summary tables.
"""

from __future__ import annotations

import json
import logging
import re
import ssl
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx
import polars as pl

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
REPORTS_DIR = ROOT_DIR / "reports"

NWDP_SOURCES = {
    "2026_2030": {
        "filename": "gwl_tel_6_hourly_cgwb_ka_2026_2030.csv",
        "url": "https://nwdp.nwic.gov.in/dataset/3782ba15-9b12-46a8-ae44-410b1f84020e/resource/b9a76d29-078e-4551-8092-e22f0e60bb45/download/gwl_tel_6_hourly_cgwb_ka_2026_2030.csv",
        "resource_page": "https://nwdp.nwic.gov.in/dataset/3782ba15-9b12-46a8-ae44-410b1f84020e/resource/b9a76d29-078e-4551-8092-e22f0e60bb45",
        "resource_id": "b9a76d29-078e-4551-8092-e22f0e60bb45",
    },
    "2021_2025": {
        "filename": "gwl_tel_6_hourly_cgwb_ka_2021_2025.csv",
        "url": "https://nwdp.nwic.gov.in/dataset/3782ba15-9b12-46a8-ae44-410b1f84020e/resource/cd3f04e8-966a-41d3-9c18-f0122a2f3a50/download/gwl_tel_6_hourly_cgwb_ka_2021_2025.csv",
        "resource_page": "https://nwdp.nwic.gov.in/dataset/3782ba15-9b12-46a8-ae44-410b1f84020e/resource/cd3f04e8-966a-41d3-9c18-f0122a2f3a50",
        "resource_id": "cd3f04e8-966a-41d3-9c18-f0122a2f3a50",
    },
}

BENGALURU_KEYWORDS = ("bengaluru", "bangalore")
ADUGODI_LAT = 12.94
ADUGODI_LON = 77.70
OPEN_METEO_DAILY_VARS = [
    "precipitation_sum",
    "et0_fao_evapotranspiration",
    "temperature_2m_mean",
    "soil_moisture_28_to_100cm_mean",
]


def _resolve_nwdp_csv_url(client: httpx.Client, meta: dict[str, str]) -> str:
    """Resolve CSV download URL via CKAN API or resource HTML page if direct URL fails."""
    ckan_api = f"https://nwdp.nwic.gov.in/api/3/action/resource_show?id={meta['resource_id']}"
    try:
        resp = client.get(ckan_api, timeout=30.0)
        if resp.status_code == 200:
            payload = resp.json()
            url = payload.get("result", {}).get("url")
            if isinstance(url, str) and url.strip():
                return urljoin("https://nwdp.nwic.gov.in/", url.strip())
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.debug("CKAN resource_show fallback failed: %s", exc)

    resp = client.get(meta["resource_page"], timeout=30.0)
    resp.raise_for_status()
    matches = re.findall(r'href=["\']([^"\']+\.csv[^"\']*)["\']', resp.text, flags=re.IGNORECASE)
    if matches:
        return urljoin(meta["resource_page"], matches[0])
    raise RuntimeError(f"Could not resolve CSV download URL from {meta['resource_page']}")


def download_if_needed(client: httpx.Client, meta: dict[str, str]) -> dict[str, Any]:
    """Download an NWDP CSV to data/raw/ unless already cached."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    target_path = DATA_RAW_DIR / meta["filename"]
    if target_path.exists() and target_path.stat().st_size > 0:
        return {
            "path": str(target_path),
            "cached": True,
            "size_bytes": target_path.stat().st_size,
            "resolved_url": meta["url"],
        }

    candidate_url = meta["url"]
    tmp_path = target_path.with_suffix(".csv.tmp")
    for attempt in range(2):
        with client.stream("GET", candidate_url, timeout=180.0) as resp:
            content_type = resp.headers.get("content-type", "")
            if attempt == 0 and (resp.status_code == 404 or "text/html" in content_type.lower()):
                candidate_url = _resolve_nwdp_csv_url(client, meta)
                continue
            resp.raise_for_status()
            with tmp_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    fh.write(chunk)
        tmp_path.replace(target_path)
        return {
            "path": str(target_path),
            "cached": False,
            "size_bytes": target_path.stat().st_size,
            "resolved_url": str(resp.url),
        }

    raise RuntimeError(f"Failed to download {meta['filename']}")


def _find_col(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    """Find first matching column by exact lower-case or substring match."""
    lower_map = {c.lower().strip(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for cand in candidates:
        for col_low, col_orig in lower_map.items():
            if cand in col_low:
                return col_orig
    return None


def _parse_timestamps(series: pl.Series) -> pl.Series:
    """Parse common timestamp string formats into Datetime."""
    if series.dtype in (pl.Datetime, pl.Date):
        return series.cast(pl.Datetime)
    s_utf8 = series.cast(pl.Utf8).str.strip_chars()
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%Y-%m-%d",
        "%d-%m-%Y",
    ]
    for fmt in formats:
        parsed = s_utf8.str.to_datetime(format=fmt, strict=False)
        if parsed.null_count() < len(series):
            return parsed
    return s_utf8.str.to_datetime(strict=False)


def inspect_nwdp_csv(csv_path: Path) -> tuple[dict[str, Any], pl.DataFrame, dict[str, str | None]]:
    """Inspect an NWDP CSV and return metadata + normalized DataFrame."""
    df = pl.read_csv(csv_path, infer_schema_length=10000, ignore_errors=True)
    cols = df.columns

    col_map = {
        "station_code": _find_col(cols, ("station_code", "stationcode", "site_id", "wlcode", "station_id")),
        "station_name": _find_col(cols, ("station_name", "stationname", "station", "site_name", "location")),
        "district": _find_col(cols, ("district", "district_name", "dist_name")),
        "lat": _find_col(cols, ("latitude", "lat")),
        "lon": _find_col(cols, ("longitude", "lon", "long")),
        "rl_msl": _find_col(cols, ("rl_msl", "rl", "msl", "elevation", "reduced_level")),
        "timestamp": _find_col(
            cols,
            (
                "data acquisition time",
                "acquisition time",
                "data_time",
                "datatime",
                "date_time",
                "timestamp",
                "datetime",
                "date",
                "obs_date",
            ),
        ),
        "depth": _find_col(
            cols,
            ("groundwater level", "water_level", "waterlevel", "gwl", "depth", "value", "level", "gw_level"),
        ),
    }

    ts_col = col_map["timestamp"]
    if ts_col is not None:
        df = df.with_columns(_parse_timestamps(df[ts_col]).alias("_parsed_ts"))
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Datetime).alias("_parsed_ts"))

    depth_col = col_map["depth"]
    if depth_col is not None:
        df = df.with_columns(pl.col(depth_col).cast(pl.Float64, strict=False).alias("_depth_raw"))
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("_depth_raw"))

    st_key_col = col_map["station_code"] or col_map["station_name"]
    unique_stations = df[st_key_col].drop_nulls().n_unique() if st_key_col else None
    valid_ts = df["_parsed_ts"].drop_nulls()

    summary = {
        "columns": cols,
        "column_mapping": col_map,
        "total_rows": df.height,
        "unique_karnataka_stations": unique_stations,
        "min_timestamp": valid_ts.min().isoformat() if len(valid_ts) > 0 else None,
        "max_timestamp": valid_ts.max().isoformat() if len(valid_ts) > 0 else None,
    }
    return summary, df, col_map


def _first_float(grp: pl.DataFrame, col_name: str | None) -> float | None:
    """Return the first non-null float value in a column, rounded to 6 decimals."""
    if col_name is None:
        return None
    vals = grp[col_name].cast(pl.Float64, strict=False).drop_nulls()
    return round(float(vals[0]), 6) if len(vals) > 0 else None


def summarize_bengaluru_stations(
    df: pl.DataFrame, col_map: dict[str, str | None]
) -> list[dict[str, Any]]:
    """Filter for Bengaluru/Bangalore districts and compute per-station metrics."""
    dist_col = col_map["district"]
    if dist_col is None:
        return []

    pattern = "|".join(BENGALURU_KEYWORDS)
    blr_df = df.filter(
        pl.col(dist_col).cast(pl.Utf8).str.to_lowercase().str.contains(pattern, literal=False)
    )
    if blr_df.height == 0:
        return []

    name_col = col_map["station_name"] or col_map["station_code"]
    code_col = col_map["station_code"]
    group_cols = [c for c in (code_col, name_col, dist_col) if c is not None]
    # Deduplicate preserving order
    group_cols = list(dict.fromkeys(group_cols))

    records: list[dict[str, Any]] = []
    for keys, grp in blr_df.group_by(group_cols, maintain_order=True):
        key_dict = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,), strict=True))
        ts_series = grp["_parsed_ts"].drop_nulls().sort()
        depth_series = grp["_depth_raw"].drop_nulls()

        min_ts = ts_series.min() if len(ts_series) > 0 else None
        max_ts = ts_series.max() if len(ts_series) > 0 else None

        missing_pct: float | None = None
        if min_ts is not None and max_ts is not None and max_ts >= min_ts:
            min_slot = min_ts.replace(hour=(min_ts.hour // 6) * 6, minute=0, second=0, microsecond=0)
            max_slot = max_ts.replace(hour=(max_ts.hour // 6) * 6, minute=0, second=0, microsecond=0)
            expected_slots = int((max_slot - min_slot).total_seconds() // (6 * 3600)) + 1
            actual_slots = ts_series.dt.truncate("6h").n_unique()
            if expected_slots > 0:
                missing_pct = round(max(0.0, (1.0 - actual_slots / expected_slots) * 100.0), 2)

        records.append(
            {
                "station_code": str(key_dict.get(code_col)) if code_col else None,
                "station_name": str(key_dict.get(name_col)) if name_col else None,
                "district": str(key_dict.get(dist_col)) if dist_col else None,
                "lat": _first_float(grp, col_map["lat"]),
                "lon": _first_float(grp, col_map["lon"]),
                "rl_msl": _first_float(grp, col_map["rl_msl"]),
                "row_count": grp.height,
                "min_date": min_ts.isoformat() if min_ts is not None else None,
                "max_date": max_ts.isoformat() if max_ts is not None else None,
                "raw_depth_min": round(float(depth_series.min()), 4) if len(depth_series) > 0 else None,
                "raw_depth_median": round(float(depth_series.median()), 4) if len(depth_series) > 0 else None,
                "raw_depth_max": round(float(depth_series.max()), 4) if len(depth_series) > 0 else None,
                "missing_6h_slots_pct": missing_pct,
            }
        )

    records.sort(key=lambda r: (r["district"] or "", r["station_name"] or ""))
    return records


def probe_nwdp(client: httpx.Client) -> dict[str, Any]:
    """Download, inspect, and summarize NWDP Karnataka 6-hourly CSVs."""
    results: dict[str, Any] = {"datasets": {}, "combined_bengaluru_stations": []}
    blr_frames: list[pl.DataFrame] = []
    common_col_map: dict[str, str | None] | None = None

    for key, meta in NWDP_SOURCES.items():
        dl_info = download_if_needed(client, meta)
        summary, df, col_map = inspect_nwdp_csv(Path(dl_info["path"]))
        blr_stations = summarize_bengaluru_stations(df, col_map)
        results["datasets"][key] = {
            "download": dl_info,
            "summary": summary,
            "bengaluru_station_count": len(blr_stations),
            "bengaluru_stations": blr_stations,
        }
        dist_col = col_map["district"]
        if dist_col is not None:
            pattern = "|".join(BENGALURU_KEYWORDS)
            blr_sub = df.filter(
                pl.col(dist_col).cast(pl.Utf8).str.to_lowercase().str.contains(pattern, literal=False)
            )
            if common_col_map is None:
                common_col_map = col_map
                blr_frames.append(blr_sub)
            elif blr_sub.columns == blr_frames[0].columns:
                blr_frames.append(blr_sub)

    if blr_frames and common_col_map is not None:
        combined_df = pl.concat(blr_frames, how="vertical_relaxed")
        results["combined_bengaluru_stations"] = summarize_bengaluru_stations(combined_df, common_col_map)

    return results


def _discover_openapi_spec(client: httpx.Client) -> tuple[str | None, dict[str, Any] | None, list[str]]:
    """Discover OpenAPI spec URL from India-WRIS Swagger UI and return parsed spec."""
    base = "https://indiawris.gov.in"
    attempted: list[str] = []
    candidate_urls: list[str] = []

    for ui_url in (
        f"{base}/swagger-ui/index.html",
        f"{base}/swagger-ui/swagger-initializer.js",
        f"{base}/v3/api-docs/swagger-config",
        f"{base}/swagger-resources",
    ):
        attempted.append(ui_url)
        try:
            r = client.get(ui_url, timeout=25.0)
            if r.status_code != 200:
                continue
            text = r.text
            if ui_url.endswith("swagger-config"):
                cfg = r.json()
                if "url" in cfg:
                    candidate_urls.append(urljoin(base, cfg["url"]))
                for item in cfg.get("urls", []):
                    if isinstance(item, dict) and "url" in item:
                        candidate_urls.append(urljoin(base, item["url"]))
            elif ui_url.endswith("swagger-resources"):
                res = r.json()
                if isinstance(res, list):
                    for item in res:
                        loc = item.get("url") or item.get("location")
                        if loc:
                            candidate_urls.append(urljoin(base, loc))
            else:
                for m in re.findall(r'["\']([^"\']*(?:api-docs|swagger\.json|openapi\.json)[^"\']*)["\']', text):
                    candidate_urls.append(urljoin(ui_url, m))
                for m in re.findall(r'configUrl["\']?\s*:\s*["\']([^"\']+)["\']', text):
                    cfg_url = urljoin(ui_url, m)
                    if cfg_url not in attempted:
                        attempted.append(cfg_url)
                        try:
                            cr = client.get(cfg_url, timeout=20.0)
                            if cr.status_code == 200:
                                cfg = cr.json()
                                if "url" in cfg:
                                    candidate_urls.append(urljoin(base, cfg["url"]))
                                for item in cfg.get("urls", []):
                                    if isinstance(item, dict) and "url" in item:
                                        candidate_urls.append(urljoin(base, item["url"]))
                        except (httpx.HTTPError, ValueError) as exc:
                            logger.debug("Swagger configUrl fetch failed for %s: %s", cfg_url, exc)
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("Swagger discovery endpoint failed for %s: %s", ui_url, exc)
            continue

    candidate_urls.extend(
        [
            f"{base}/v3/api-docs",
            f"{base}/v2/api-docs",
            f"{base}/api/v3/api-docs",
            f"{base}/openapi.json",
        ]
    )
    seen: set[str] = set()
    for spec_url in candidate_urls:
        if spec_url in seen or "petstore.swagger.io" in spec_url:
            continue
        seen.add(spec_url)
        attempted.append(spec_url)
        try:
            r = client.get(spec_url, timeout=30.0)
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, dict) and ("paths" in data or "openapi" in data or "swagger" in data):
                    return spec_url, data, attempted
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("OpenAPI spec candidate failed for %s: %s", spec_url, exc)
            continue

    return None, None, attempted


def _resolve_schema_ref(spec: dict[str, Any], schema: dict[str, Any] | None) -> dict[str, Any]:
    """Resolve top-level OpenAPI $ref if present."""
    if not isinstance(schema, dict):
        return {}
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/"):
        node: Any = spec
        for part in ref[2:].split("/"):
            if isinstance(node, dict):
                node = node.get(part)
            else:
                return schema
        if isinstance(node, dict):
            return node
    return schema


def probe_indiawris(client: httpx.Client) -> dict[str, Any]:
    """Probe India-WRIS Swagger/OpenAPI spec and run 1 live GWL test request."""
    result: dict[str, Any] = {
        "swagger_ui_status": None,
        "openapi_spec_url": None,
        "gwl_endpoints": [],
        "selected_endpoint": None,
        "live_test_request": None,
        "error": None,
    }

    try:
        ui_resp = client.get("https://indiawris.gov.in/swagger-ui/index.html", timeout=25.0)
        result["swagger_ui_status"] = ui_resp.status_code
    except (httpx.HTTPError, OSError) as exc:
        result["error"] = f"Swagger UI request failed: {exc}"
        return result

    spec_url, spec, attempted = _discover_openapi_spec(client)
    result["openapi_spec_url"] = spec_url
    result["attempted_urls"] = attempted

    if not spec:
        result["error"] = "Unable to locate or parse OpenAPI JSON spec"
        return result

    paths = spec.get("paths", {})
    gwl_matches: list[dict[str, Any]] = []
    for path, methods in paths.items():
        if not isinstance(methods, dict):
            continue
        for method, op in methods.items():
            if not isinstance(op, dict):
                continue
            haystack = " ".join(
                [
                    path,
                    " ".join(op.get("tags", [])),
                    str(op.get("summary", "")),
                    str(op.get("description", "")),
                ]
            ).lower()
            if any(kw in haystack for kw in ("ground water", "groundwater", "gwl", "gwlevel")):
                params = []
                for p in op.get("parameters", []):
                    params.append(
                        {
                            "name": p.get("name"),
                            "in": p.get("in"),
                            "required": bool(p.get("required", False)),
                            "schema": p.get("schema"),
                            "description": p.get("description"),
                        }
                    )
                req_body_schema: dict[str, Any] = {}
                if "requestBody" in op:
                    content = op["requestBody"].get("content", {})
                    for mime, body_info in content.items():
                        req_body_schema[mime] = _resolve_schema_ref(spec, body_info.get("schema"))

                resp_schema: dict[str, Any] = {}
                resp_200 = op.get("responses", {}).get("200", {})
                for mime, r_info in resp_200.get("content", {}).items():
                    resp_schema[mime] = _resolve_schema_ref(spec, r_info.get("schema"))

                gwl_matches.append(
                    {
                        "path": path,
                        "method": method.upper(),
                        "summary": op.get("summary"),
                        "tags": op.get("tags", []),
                        "parameters": params,
                        "request_body_schema": req_body_schema,
                        "response_200_schema": resp_schema,
                    }
                )

    result["gwl_endpoints"] = gwl_matches
    if not gwl_matches:
        result["error"] = "No Ground Water Level endpoints found in OpenAPI paths"
        return result

    # Prefer endpoint mentioning 'level' or 'ground water level'
    selected = next(
        (ep for ep in gwl_matches if "level" in ep["path"].lower() or "level" in str(ep["summary"]).lower()),
        gwl_matches[0],
    )
    result["selected_endpoint"] = selected

    # Build one live test request for recent 7 days in Karnataka / Bengaluru Urban
    today = datetime.now(UTC).date()
    start_date = today - timedelta(days=7)
    end_date = today

    base_server = "https://indiawris.gov.in"
    servers = spec.get("servers")
    if isinstance(servers, list) and servers and isinstance(servers[0], dict) and servers[0].get("url"):
        base_server = urljoin(base_server, servers[0]["url"])

    target_url = urljoin(base_server.rstrip("/") + "/", selected["path"].lstrip("/"))
    query_params: dict[str, Any] = {}
    for p in selected["parameters"]:
        if p["in"] != "query":
            continue
        pname = str(p["name"])
        low = pname.lower()
        if "state" in low:
            query_params[pname] = "Karnataka"
        elif "district" in low:
            query_params[pname] = "Bengaluru Urban"
        elif "start" in low or "from" in low:
            query_params[pname] = start_date.strftime("%Y-%m-%d")
        elif "end" in low or "to" in low:
            query_params[pname] = end_date.strftime("%Y-%m-%d")
        elif "agency" in low:
            query_params[pname] = "CGWB"
        elif "page" in low:
            query_params[pname] = 0
        elif "size" in low or "limit" in low:
            query_params[pname] = 10
        elif p["required"]:
            query_params[pname] = "0"

    json_body: dict[str, Any] | None = None
    if selected["method"] == "POST" and selected["request_body_schema"]:
        first_schema = next(iter(selected["request_body_schema"].values()))
        props = first_schema.get("properties", {}) if isinstance(first_schema, dict) else {}
        json_body = {}
        for prop_name in props:
            low = prop_name.lower()
            if "state" in low:
                json_body[prop_name] = "Karnataka"
            elif "district" in low:
                json_body[prop_name] = "Bengaluru Urban"
            elif "start" in low or "from" in low:
                json_body[prop_name] = start_date.strftime("%Y-%m-%d")
            elif "end" in low or "to" in low:
                json_body[prop_name] = end_date.strftime("%Y-%m-%d")
            elif "agency" in low:
                json_body[prop_name] = "CGWB"

    t0 = time.perf_counter()
    try:
        resp = client.request(
            selected["method"],
            target_url,
            params=query_params or None,
            json=json_body,
            timeout=30.0,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        sample_keys: list[str] = []
        record_count: int | None = None
        response_excerpt: Any = None
        try:
            body = resp.json()
            if isinstance(body, dict):
                sample_keys = list(body.keys())
                data_field = body.get("data")
                if isinstance(data_field, list):
                    record_count = len(data_field)
                    if data_field and isinstance(data_field[0], dict):
                        sample_keys = list(body.keys()) + [f"data[0].{k}" for k in data_field[0]]
                response_excerpt = {k: (f"<list len={len(v)}>" if isinstance(v, list) else v) for k, v in body.items()}
            elif isinstance(body, list):
                record_count = len(body)
                if body and isinstance(body[0], dict):
                    sample_keys = list(body[0].keys())
        except (ValueError, KeyError, TypeError):
            response_excerpt = resp.text[:300]

        result["live_test_request"] = {
            "url": str(resp.url),
            "method": selected["method"],
            "query_params": query_params,
            "json_body": json_body,
            "http_status": resp.status_code,
            "latency_ms": latency_ms,
            "record_count": record_count,
            "sample_keys": sample_keys,
            "response_excerpt": response_excerpt,
        }
    except (httpx.HTTPError, OSError) as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        result["live_test_request"] = {
            "url": target_url,
            "method": selected["method"],
            "query_params": query_params,
            "json_body": json_body,
            "http_status": None,
            "latency_ms": latency_ms,
            "error": str(exc),
        }

    return result


def _inspect_open_meteo_payload(
    client: httpx.Client,
    url: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Call Open-Meteo endpoint and return status, row counts, and null counts."""
    t0 = time.perf_counter()
    try:
        resp = client.get(url, params=params, timeout=30.0)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status_code != 200:
            return {
                "url": str(resp.url),
                "http_status": resp.status_code,
                "latency_ms": latency_ms,
                "row_count": 0,
                "null_counts": {},
                "error": resp.text[:400],
            }
        data = resp.json()
        daily = data.get("daily", {})
        times = daily.get("time", [])
        null_counts = {
            var: sum(1 for v in daily.get(var, []) if v is None)
            for var in params["daily"].split(",")
        }
        return {
            "url": str(resp.url),
            "http_status": resp.status_code,
            "latency_ms": latency_ms,
            "start_date": times[0] if times else None,
            "end_date": times[-1] if times else None,
            "row_count": len(times),
            "null_counts": null_counts,
        }
    except (httpx.HTTPError, OSError, ValueError) as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "url": url,
            "http_status": None,
            "latency_ms": latency_ms,
            "row_count": 0,
            "null_counts": {},
            "error": str(exc),
        }


def probe_open_meteo(client: httpx.Client) -> dict[str, Any]:
    """Probe Open-Meteo Archive (7 recent days) and Forecast (7 days ahead) for Adugodi."""
    today = datetime.now(UTC).date()
    # Archive API typically lags ERA5 by ~5 days; probe recent 7-day window ending today-6d,
    # and also check forecast API with forecast_days=7.
    archive_end = today - timedelta(days=6)
    archive_start = archive_end - timedelta(days=6)

    archive_res = _inspect_open_meteo_payload(
        client,
        "https://archive-api.open-meteo.com/v1/archive",
        {
            "latitude": ADUGODI_LAT,
            "longitude": ADUGODI_LON,
            "start_date": archive_start.isoformat(),
            "end_date": archive_end.isoformat(),
            "daily": ",".join(OPEN_METEO_DAILY_VARS),
            "timezone": "Asia/Kolkata",
        },
    )

    forecast_res = _inspect_open_meteo_payload(
        client,
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": ADUGODI_LAT,
            "longitude": ADUGODI_LON,
            "forecast_days": 7,
            "daily": ",".join(OPEN_METEO_DAILY_VARS),
            "timezone": "Asia/Kolkata",
        },
    )

    return {
        "location": {"name": "Adugodi", "lat": ADUGODI_LAT, "lon": ADUGODI_LON},
        "archive_api": archive_res,
        "forecast_api": forecast_res,
    }


def print_stdout_summary(report: dict[str, Any]) -> None:
    """Print readable Bengaluru station summary table and API status summary."""
    print("=" * 88)
    print("AQUIFEROPS-BLR PHASE 0 LIVE DATA PROBE")
    print("=" * 88)

    nwdp = report["nwdp_cgwb"]
    for key, ds in nwdp["datasets"].items():
        s = ds["summary"]
        print(f"\n[NWDP {key}] file={ds['download']['path']} (cached={ds['download']['cached']})")
        print(f"  Columns ({len(s['columns'])}): {s['columns']}")
        print(
            f"  KA rows={s['total_rows']:,} | unique KA stations={s['unique_karnataka_stations']} | "
            f"range={s['min_timestamp']} .. {s['max_timestamp']} | BLR stations={ds['bengaluru_station_count']}"
        )

    stations = nwdp["combined_bengaluru_stations"]
    print(f"\n--- Combined Bengaluru Stations ({len(stations)}) ---")
    header = (
        f"{'Station':<26} {'District':<16} {'Lat':>8} {'Lon':>8} {'RL':>7} "
        f"{'Rows':>6} {'MinDate':<10} {'MaxDate':<10} {'RawMin':>8} {'RawMed':>8} {'RawMax':>8} {'Miss%':>6}"
    )
    print(header)
    print("-" * len(header))
    for st in stations:
        print(
            f"{(st['station_name'] or '')[:25]:<26} "
            f"{(st['district'] or '')[:15]:<16} "
            f"{(st['lat'] if st['lat'] is not None else 0.0):>8.4f} "
            f"{(st['lon'] if st['lon'] is not None else 0.0):>8.4f} "
            f"{(st['rl_msl'] if st['rl_msl'] is not None else 0.0):>7.1f} "
            f"{st['row_count']:>6} "
            f"{(st['min_date'] or '')[:10]:<10} "
            f"{(st['max_date'] or '')[:10]:<10} "
            f"{(st['raw_depth_min'] if st['raw_depth_min'] is not None else float('nan')):>8.2f} "
            f"{(st['raw_depth_median'] if st['raw_depth_median'] is not None else float('nan')):>8.2f} "
            f"{(st['raw_depth_max'] if st['raw_depth_max'] is not None else float('nan')):>8.2f} "
            f"{(st['missing_6h_slots_pct'] if st['missing_6h_slots_pct'] is not None else float('nan')):>6.2f}"
        )

    wris = report["india_wris"]
    print("\n--- India-WRIS API ---")
    print(
        f"  Swagger UI status={wris['swagger_ui_status']} | OpenAPI spec={wris['openapi_spec_url']} | "
        f"GWL endpoints found={len(wris['gwl_endpoints'])}"
    )
    if wris.get("live_test_request"):
        lt = wris["live_test_request"]
        print(
            f"  Test {lt['method']} {lt['url']} -> status={lt['http_status']} | "
            f"latency={lt['latency_ms']} ms | records={lt.get('record_count')} | keys={lt.get('sample_keys')}"
        )
    if wris.get("error"):
        print(f"  Error: {wris['error']}")

    om = report["open_meteo"]
    print("\n--- Open-Meteo API (Adugodi 12.94, 77.70) ---")
    for label in ("archive_api", "forecast_api"):
        sub = om[label]
        print(
            f"  {label}: status={sub['http_status']} | latency={sub['latency_ms']} ms | "
            f"rows={sub['row_count']} | range={sub.get('start_date')}..{sub.get('end_date')} | "
            f"nulls={sub['null_counts']}"
        )
        if sub.get("error"):
            print(f"    error={sub['error']}")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ssl_ctx = ssl.create_default_context()
    with httpx.Client(
        follow_redirects=True,
        verify=ssl_ctx,
        headers={"User-Agent": "AquiferOps-BLR/0.1"},
    ) as client:
        nwdp_report = probe_nwdp(client)
        wris_report = probe_indiawris(client)
        meteo_report = probe_open_meteo(client)

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "nwdp_cgwb": nwdp_report,
        "india_wris": wris_report,
        "open_meteo": meteo_report,
    }

    out_path = REPORTS_DIR / "phase0_probe.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_stdout_summary(report)
    print(f"\nSaved Phase 0 probe report to {out_path}")


if __name__ == "__main__":
    main()
