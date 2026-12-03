"""Active Bengaluru 7/14/30-day forecast generation using MLflow @champion + Naive h=7."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import mlflow
import numpy as np
import polars as pl
import yaml
from dotenv import load_dotenv

from aquifer_ops.models.lstm_torch import LSTMDeltaForecaster
from aquifer_ops.models.naive import SeasonalNaiveForecaster

logger = logging.getLogger(__name__)

DEFAULT_PANEL_PATH = Path("data/curated/panel_features.parquet")
DEFAULT_SENSOR_HEALTH_PATH = Path("data/curated/sensor_health.parquet")
DEFAULT_STATION_CONFIG = Path("configs/stations_bengaluru.yaml")
DEFAULT_DUCKDB_PATH = Path("data/curated/aquifer.duckdb")
DEFAULT_FORECAST_PARQUET = Path("data/curated/live_forecasts.parquet")
DEFAULT_FORECAST_JSON = Path("reports/latest_forecasts.json")
DEFAULT_MLFLOW_URI = "sqlite:///mlflow.db"


def _resolve_tracking_uri() -> str:
    load_dotenv()
    env_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if env_uri and "your_dagshub_username" not in env_uri:
        return env_uri
    return DEFAULT_MLFLOW_URI


def _load_station_metadata(config_path: Path) -> dict[str, dict[str, Any]]:
    if not config_path.exists():
        return {}
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return {
        str(item["station_id"]): item
        for item in cfg.get("stations", [])
        if item.get("station_id")
    }


def _load_champion_forecaster(
    horizon: int,
    tracking_uri: str,
) -> tuple[Any | None, str]:
    """Load MLflow @champion forecaster for horizon h, or return (None, fallback_label)."""
    model_name = f"aquifer-blr-h{horizon}"
    try:
        mlflow.set_tracking_uri(tracking_uri)
        pyfunc_model = mlflow.pyfunc.load_model(f"models:/{model_name}@champion")
        wrapped = pyfunc_model.unwrap_python_model()
        bundle = getattr(wrapped, "_bundle", None)
        if bundle is not None and "forecaster" in bundle:
            forecaster = bundle["forecaster"]
            label = f"{getattr(forecaster, 'name', 'mlflow')}@champion"
            return forecaster, label
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load models:/%s@champion (%s); using local fallback.", model_name, exc)
    return None, "local_fallback"


def _predict_horizon(
    forecaster: Any,
    eval_df: pl.DataFrame,
    history_panel: pl.DataFrame,
    horizon: int,
) -> np.ndarray:
    """Invoke forecaster.predict with 60-day history_panel if supported."""
    if isinstance(forecaster, LSTMDeltaForecaster):
        return forecaster.predict(eval_df, history_panel=history_panel)[horizon]
    return forecaster.predict(eval_df)[horizon]


def generate_live_forecasts(
    *,
    panel_path: Path = DEFAULT_PANEL_PATH,
    sensor_health_path: Path = DEFAULT_SENSOR_HEALTH_PATH,
    station_config_path: Path = DEFAULT_STATION_CONFIG,
    duckdb_path: Path = DEFAULT_DUCKDB_PATH,
    parquet_out: Path = DEFAULT_FORECAST_PARQUET,
    json_out: Path = DEFAULT_FORECAST_JSON,
    persist: bool = True,
) -> dict[str, Any]:
    """Generate active 7d, 14d, and 30d forecasts for all non-corrupted Bengaluru stations."""
    panel = pl.read_parquet(panel_path).with_columns(pl.col("date").cast(pl.Date))
    health = pl.read_parquet(sensor_health_path)
    station_meta = _load_station_metadata(station_config_path)

    healthy_ids = health.filter(pl.col("status") != "corrupted").select(
        ["station_id", pl.col("status").alias("sensor_status")]
    )

    blr_panel = (
        panel.filter(pl.col("is_bengaluru") == 1)
        .join(healthy_ids, on="station_id", how="inner")
        .sort(["station_id", "date"])
    )
    latest_obs = (
        blr_panel.filter(pl.col("depth_bgl_m").is_not_null())
        .group_by("station_id", maintain_order=True)
        .tail(1)
        .sort(["is_bengaluru_urban", "station_id"], descending=[True, False])
    )

    if latest_obs.is_empty():
        raise ValueError("No non-corrupted Bengaluru stations with observed telemetry found.")

    tracking_uri = _resolve_tracking_uri()

    # h=7: Seasonal-Naive baseline (ML candidates rejected by Phase 2 promotion gate)
    naive_forecaster = SeasonalNaiveForecaster().fit(panel)
    pred_7 = _predict_horizon(naive_forecaster, latest_obs, blr_panel, 7)
    model_h7_label = "seasonal_naive"

    # h=14 and h=30: MLflow @champion models with local fallback
    f14, model_h14_label = _load_champion_forecaster(14, tracking_uri)
    f30, model_h30_label = _load_champion_forecaster(30, tracking_uri)

    fallback_lstm: LSTMDeltaForecaster | None = None
    if f14 is None or f30 is None:
        max_date = panel["date"].max()
        fallback_lstm = LSTMDeltaForecaster().fit(panel, cutoff_date=max_date)
        if f14 is None:
            f14 = fallback_lstm
            model_h14_label = "lstm_torch_local"
        if f30 is None:
            f30 = fallback_lstm
            model_h30_label = "lstm_torch_local"

    pred_14 = _predict_horizon(f14, latest_obs, blr_panel, 14)
    pred_30 = _predict_horizon(f30, latest_obs, blr_panel, 30)

    records: list[dict[str, Any]] = []
    for idx, row in enumerate(latest_obs.iter_rows(named=True)):
        sid = str(row["station_id"])
        meta = station_meta.get(sid, {})
        origin_d = row["date"]
        cur_depth = round(float(row["depth_bgl_m"]), 4)
        p7 = round(float(pred_7[idx]), 4)
        p14 = round(float(pred_14[idx]), 4)
        p30 = round(float(pred_30[idx]), 4)
        records.append(
            {
                "station_id": sid,
                "district": str(row["district"]),
                "cgwb_block": str(meta.get("assessment_block") or row.get("block") or ""),
                "in_gres_status": str(meta.get("in_gres_status") or "Unknown"),
                "lat": round(float(row["lat"]), 6),
                "lon": round(float(row["lon"]), 6),
                "rl_msl": round(float(row["rl_msl"]), 2) if row["rl_msl"] is not None else None,
                "is_bengaluru_urban": bool(row["is_bengaluru_urban"]),
                "sensor_status": str(row["sensor_status"]),
                "origin_date": origin_d.isoformat(),
                "current_depth_bgl_m": cur_depth,
                "pred_depth_7d": p7,
                "pred_depth_14d": p14,
                "pred_depth_30d": p30,
                "pred_delta_30d": round(p30 - cur_depth, 4),
                "forecast_date_7d": (origin_d + timedelta(days=7)).isoformat(),
                "forecast_date_14d": (origin_d + timedelta(days=14)).isoformat(),
                "forecast_date_30d": (origin_d + timedelta(days=30)).isoformat(),
                "model_h7": model_h7_label,
                "model_h14": model_h14_label,
                "model_h30": model_h30_label,
            }
        )

    forecast_df = pl.DataFrame(records)
    urban_count = sum(1 for r in records if r["is_bengaluru_urban"])
    rural_count = len(records) - urban_count

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "station_count": len(records),
        "bengaluru_urban_count": urban_count,
        "bengaluru_rural_count": rural_count,
        "models_used": {
            "h7": model_h7_label,
            "h14": model_h14_label,
            "h30": model_h30_label,
        },
        "forecasts": records,
    }

    if persist:
        parquet_out.parent.mkdir(parents=True, exist_ok=True)
        forecast_df.write_parquet(parquet_out)

        duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        conn = duckdb.connect(str(duckdb_path))
        try:
            conn.register("_tmp_live_forecasts", forecast_df.to_arrow())
            conn.execute(
                "CREATE OR REPLACE TABLE live_forecasts AS SELECT * FROM _tmp_live_forecasts"
            )
            conn.unregister("_tmp_live_forecasts")
        finally:
            conn.close()

        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info(
            "Persisted %d active Bengaluru forecasts -> %s, %s, and DuckDB",
            len(records),
            parquet_out,
            json_out,
        )

    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate active Bengaluru 7/14/30d forecasts.")
    parser.add_argument("--panel-path", type=Path, default=DEFAULT_PANEL_PATH)
    parser.add_argument("--sensor-health-path", type=Path, default=DEFAULT_SENSOR_HEALTH_PATH)
    parser.add_argument("--station-config", type=Path, default=DEFAULT_STATION_CONFIG)
    parser.add_argument("--duckdb-path", type=Path, default=DEFAULT_DUCKDB_PATH)
    parser.add_argument("--parquet-out", type=Path, default=DEFAULT_FORECAST_PARQUET)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_FORECAST_JSON)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    payload = generate_live_forecasts(
        panel_path=args.panel_path,
        sensor_health_path=args.sensor_health_path,
        station_config_path=args.station_config,
        duckdb_path=args.duckdb_path,
        parquet_out=args.parquet_out,
        json_out=args.json_out,
        persist=True,
    )
    print(
        json.dumps(
            {
                "station_count": payload["station_count"],
                "bengaluru_urban_count": payload["bengaluru_urban_count"],
                "models_used": payload["models_used"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
