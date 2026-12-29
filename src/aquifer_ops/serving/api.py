"""FastAPI serving backend for Plumbline (zero-Torch, zero-Polars runtime)."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import yaml
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from aquifer_ops.serving.dashboard import render_dashboard
from aquifer_ops.serving.runtime import (
    NumpyLSTMForecaster,
    RuntimeLightGBMForecaster,
    RuntimeSeasonalNaiveForecaster,
    apply_recent_shocks_pd,
)

logger = logging.getLogger(__name__)

# Verified IN-GRES 2024 / 2025-26 extraction % where published; other Urban blocks are Over-Exploited (>100%)
BLOCK_EXPLOITATION_PCT: dict[str, float | None] = {
    "Bangalore East": 395.0,
    "Bangalore City": 242.1,
    "Bangalore North": None,
    "Bangalore South": None,
    "Yelahanka": None,
    "Anekal": None,
}

BLOCK_IISC_PROXIMITY: dict[str, str] = {
    "Bangalore East": "Critical Periphery Belt (395% IN-GRES; adjacent to Whitefield/Mahadevapura stress wards)",
    "Bangalore City": "Urban Core Over-Exploited Zone (242.1% IN-GRES; Cauvery/leakage-buffered shallow core)",
    "Bangalore North": "Northern Over-Exploited Corridor (Hebbal/IISc/Dasanapura deep-fracture gradient)",
    "Bangalore South": "Southern Over-Exploited Belt (Electronic City/Singasandra/Bannerghatta corridor)",
    "Yelahanka": "Northern Peri-Urban Growth Belt (Yelahanka/Hesaraghatta Over-Exploited block)",
    "Anekal": "Southern Industrial/Peri-Urban Belt (Anekal Over-Exploited block)",
}

HYDROGEOLOGICAL_NOTE = (
    "Per-ward IDW/Kriging choropleth interpolation is intentionally disabled: Bengaluru Urban has "
    "17 CGWB telemetric DWLR stations (~13–16 non-corrupted) across 369 GBA wards sitting over a "
    "fractured crystalline granite-gneiss aquifer where adjacent borewells tap disconnected fractures."
)


class PredictRequest(BaseModel):
    """Scenario simulation input parameters."""

    station_id: str = Field(..., description="Exact CGWB DWLR station_id")
    rainfall_shock_pct: float = Field(0.0, ge=-80.0, le=100.0)
    et0_shock_pct: float = Field(0.0, ge=-50.0, le=50.0)
    pumping_shock_pct: float = Field(0.0, ge=-50.0, le=100.0)


def _to_date(val: Any) -> date:
    if isinstance(val, date):
        return val
    return pd.Timestamp(val).date()


def _load_serving_bundle() -> dict[str, Any]:
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)

    reports_dir = Path("reports")
    serving_dir = Path("artifacts/serving")
    curated_dir = Path("data/curated")

    forecasts_payload = json.loads((reports_dir / "latest_forecasts.json").read_text(encoding="utf-8"))
    drift_summary = json.loads((reports_dir / "latest_drift.json").read_text(encoding="utf-8"))
    sensor_health = json.loads((reports_dir / "phase1_sensor_health.json").read_text(encoding="utf-8"))
    backtest_report = json.loads((reports_dir / "phase2_backtest.json").read_text(encoding="utf-8"))
    station_cfg = yaml.safe_load(Path("configs/stations_bengaluru.yaml").read_text(encoding="utf-8")) or {}

    panel_path = (
        serving_dir / "bengaluru_panel_recent.parquet"
        if (serving_dir / "bengaluru_panel_recent.parquet").exists()
        else curated_dir / "panel_features.parquet"
    )
    panel_df = pd.read_parquet(panel_path, engine="pyarrow")
    if (panel_df["is_bengaluru"] != 1).any():
        panel_df = panel_df[panel_df["is_bengaluru"] == 1].copy()
    panel_df["date"] = pd.to_datetime(panel_df["date"]).dt.date
    panel_df = panel_df.sort_values(["station_id", "date"]).reset_index(drop=True)

    bt_path = (
        serving_dir / "bengaluru_backtest_recent.parquet"
        if (serving_dir / "bengaluru_backtest_recent.parquet").exists()
        else curated_dir / "backtest_predictions.parquet"
    )
    if bt_path.exists():
        backtest_preds = pd.read_parquet(bt_path, engine="pyarrow")
        if (backtest_preds["is_bengaluru"] != 1).any():
            backtest_preds = backtest_preds[backtest_preds["is_bengaluru"] == 1].copy()
        backtest_preds["target_date"] = pd.to_datetime(backtest_preds["target_date"]).dt.date
    else:
        backtest_preds = pd.DataFrame()

    models: dict[str, Any] = {}
    try:
        models["lstm_numpy"] = NumpyLSTMForecaster.load(serving_dir)
    except Exception as exc:  # noqa: BLE001
        logger.warning("NumpyLSTMForecaster unavailable in %s: %s", serving_dir, exc)

    try:
        models["lgbm_delta"] = RuntimeLightGBMForecaster.load(serving_dir)
    except Exception as exc:  # noqa: BLE001
        logger.warning("RuntimeLightGBMForecaster unavailable in %s: %s", serving_dir, exc)

    try:
        models["seasonal_naive"] = RuntimeSeasonalNaiveForecaster.load(serving_dir)
    except Exception as exc:  # noqa: BLE001
        logger.warning("RuntimeSeasonalNaiveForecaster unavailable in %s: %s", serving_dir, exc)

    health_status_map: dict[str, dict[str, Any]] = {}
    for cohort_key in ("bengaluru_urban", "bengaluru_rural"):
        for st in sensor_health["station_health"][cohort_key]["stations"]:
            health_status_map[str(st["station_id"])] = st

    forecast_map = {str(f["station_id"]): f for f in forecasts_payload["forecasts"]}

    return {
        "forecasts_payload": forecasts_payload,
        "forecast_map": forecast_map,
        "drift_summary": drift_summary,
        "drift_html_path": reports_dir / "latest_drift.html",
        "sensor_health": sensor_health,
        "health_status_map": health_status_map,
        "backtest_report": backtest_report,
        "stations_cfg": station_cfg.get("stations", []),
        "panel_df": panel_df,
        "backtest_preds": backtest_preds,
        "models": models,
    }


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """Load serving bundle on startup."""
    app_instance.state.bundle = _load_serving_bundle()
    yield


app = FastAPI(
    title="Plumbline",
    description="Plumbline — Bengaluru & Karnataka Groundwater Telemetry, Forecasting & Drift-Defense API",
    version="0.1.0",
    lifespan=lifespan,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_bundle(request: Request) -> dict[str, Any]:
    bundle = getattr(request.app.state, "bundle", None)
    if bundle is None:
        bundle = _load_serving_bundle()
        request.app.state.bundle = bundle
    return bundle


def _format_station_record(
    cfg_item: dict[str, Any],
    forecast_map: dict[str, Any],
    health_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    sid = str(cfg_item["station_id"])
    block = str(cfg_item.get("assessment_block", ""))
    in_gres = str(cfg_item.get("in_gres_status", "Unknown"))
    district = str(cfg_item.get("district", ""))
    h_info = health_map.get(sid, {})
    status = str(h_info.get("status", "unknown"))
    fc = forecast_map.get(sid)

    exp_pct = BLOCK_EXPLOITATION_PCT.get(block)
    iisc_prox = BLOCK_IISC_PROXIMITY.get(
        block,
        f"{block} ({in_gres} IN-GRES; Bengaluru Rural periphery)",
    )

    if status == "corrupted" or fc is None:
        latest_ts = h_info.get("latest_valid_ts")
        return {
            "station_id": sid,
            "district": district,
            "cgwb_block": block,
            "in_gres_status": in_gres,
            "block_exploitation_pct": exp_pct,
            "status": status,
            "lat": float(cfg_item["lat"]),
            "lon": float(cfg_item["lon"]),
            "rl_msl": float(cfg_item["rl_msl"]),
            "is_bengaluru_urban": district.lower() == "bangalore urban",
            "origin_date": str(latest_ts)[:10] if latest_ts else None,
            "current_depth_bgl_m": None,
            "pred_depth_7d": None,
            "pred_depth_14d": None,
            "pred_depth_30d": None,
            "pred_delta_30d": None,
            "iisc_stress_proximity": iisc_prox,
            "excluded_reason": "Quarantined (>25% positive raw sensor polarity anomalies)",
        }

    return {
        "station_id": sid,
        "district": district,
        "cgwb_block": block,
        "in_gres_status": in_gres,
        "block_exploitation_pct": exp_pct,
        "status": status,
        "lat": fc["lat"],
        "lon": fc["lon"],
        "rl_msl": fc["rl_msl"],
        "is_bengaluru_urban": bool(fc["is_bengaluru_urban"]),
        "origin_date": fc["origin_date"],
        "current_depth_bgl_m": fc["current_depth_bgl_m"],
        "pred_depth_7d": fc["pred_depth_7d"],
        "pred_depth_14d": fc["pred_depth_14d"],
        "pred_depth_30d": fc["pred_depth_30d"],
        "pred_delta_30d": fc["pred_delta_30d"],
        "iisc_stress_proximity": iisc_prox,
    }


@app.get("/", response_class=HTMLResponse)
def dashboard_home(request: Request) -> HTMLResponse:
    """Render interactive Bengaluru groundwater stress dashboard."""
    bundle = _get_bundle(request)
    return render_dashboard(request, bundle)


@app.get("/health")
def health_check(request: Request) -> dict[str, Any]:
    """Return service health, active @champion models, MLflow run IDs, and circuit breaker."""
    bundle = _get_bundle(request)
    health = bundle["sensor_health"]
    backtest = bundle["backtest_report"]
    forecasts = bundle["forecasts_payload"]
    return {
        "status": "ok",
        "active_models": forecasts.get(
            "models_used",
            {"h7": "seasonal_naive", "h14": "lstm_torch@champion", "h30": "lstm_torch@champion"},
        ),
        "mlflow_run_ids": backtest.get("mlflow", {}).get("run_ids", {}),
        "last_ingestion_timestamp": health.get("dataset_max_ts"),
        "bengaluru_urban_outage_pct": health.get("bengaluru_urban_outage_pct"),
        "circuit_breaker_halted": bool(health.get("retrain_halted", False)),
    }


@app.get("/v1/stations/bengaluru")
def get_bengaluru_stations(
    request: Request,
    include_rural: bool = Query(False, description="Include 15 Bangalore Rural stations"),
) -> dict[str, Any]:
    """Return Bangalore Urban (17) or all Bengaluru (32) stations + 6 CGWB block rollup."""
    bundle = _get_bundle(request)
    forecast_map = bundle["forecast_map"]
    health_map = bundle["health_status_map"]

    records = []
    for cfg in bundle["stations_cfg"]:
        is_urban = str(cfg.get("district", "")).strip().lower() == "bangalore urban"
        if not include_rural and not is_urban:
            continue
        records.append(_format_station_record(cfg, forecast_map, health_map))

    records.sort(
        key=lambda r: (
            1 if r["status"] == "corrupted" else 0,
            -(r["pred_delta_30d"] if r["pred_delta_30d"] is not None else -999.0),
            r["station_id"],
        )
    )

    blocks: list[dict[str, Any]] = []
    for block_name, exp_pct in BLOCK_EXPLOITATION_PCT.items():
        b_stns = [r for r in records if r["cgwb_block"] == block_name]
        active = [r for r in b_stns if r["pred_delta_30d"] is not None]
        mean_delta = (
            round(sum(r["pred_delta_30d"] for r in active) / len(active), 4) if active else None
        )
        mean_depth = (
            round(sum(r["current_depth_bgl_m"] for r in active) / len(active), 4) if active else None
        )
        blocks.append(
            {
                "cgwb_block": block_name,
                "in_gres_status": "Over-Exploited",
                "block_exploitation_pct": exp_pct,
                "total_stations": len(b_stns),
                "active_stations": len(active),
                "mean_current_depth_m": mean_depth,
                "mean_pred_delta_30d_m": mean_delta,
                "iisc_stress_proximity": BLOCK_IISC_PROXIMITY[block_name],
            }
        )
    blocks.sort(
        key=lambda b: (
            -(b["mean_pred_delta_30d_m"] if b["mean_pred_delta_30d_m"] is not None else -999.0),
            b["cgwb_block"],
        )
    )

    return {
        "count": len(records),
        "include_rural": include_rural,
        "hydrogeological_note": HYDROGEOLOGICAL_NOTE,
        "blocks": blocks,
        "stations": records,
    }


@app.get("/v1/stations/{station_id}/history")
def get_station_history(
    request: Request,
    station_id: str,
    horizon: int = Query(30, ge=7, le=30),
) -> dict[str, Any]:
    """Return latest 180d observed depth, backtest comparison, and active 7/14/30d forecasts."""
    bundle = _get_bundle(request)
    cfg_match = next(
        (c for c in bundle["stations_cfg"] if str(c["station_id"]) == station_id), None
    )
    if cfg_match is None:
        raise HTTPException(status_code=404, detail=f"Unknown station_id: {station_id}")

    st_record = _format_station_record(
        cfg_match, bundle["forecast_map"], bundle["health_status_map"]
    )

    panel_df: pd.DataFrame = bundle["panel_df"]
    panel_st = (
        panel_df[(panel_df["station_id"] == station_id) & panel_df["depth_bgl_m"].notna()]
        .sort_values("date")
        .tail(180)
    )
    observed_180d = [
        {
            "date": _to_date(d).isoformat(),
            "depth_bgl_m": round(float(depth), 4),
            "daily_range_m": round(float(dr), 4) if pd.notna(dr) else None,
        }
        for d, depth, dr in zip(
            panel_st["date"].tolist(),
            panel_st["depth_bgl_m"].tolist(),
            panel_st["daily_range_m"].tolist(),
            strict=True,
        )
    ]

    valid_h = horizon if horizon in (7, 14, 30) else 30
    bt_df: pd.DataFrame = bundle["backtest_preds"]
    backtest_comparison: dict[str, list[dict[str, Any]]] = {}
    if not bt_df.empty:
        st_bt = bt_df[
            (bt_df["station_id"] == station_id) & (bt_df["horizon"] == valid_h)
        ].sort_values("target_date")
        for m_name in ("seasonal_naive", "lgbm_delta", "lstm_torch"):
            sub = st_bt[st_bt["model"] == m_name]
            backtest_comparison[m_name] = [
                {
                    "date": _to_date(td).isoformat(),
                    "y_true_depth_m": round(float(yt), 4),
                    "y_pred_depth_m": round(float(yp), 4),
                }
                for td, yt, yp in zip(
                    sub["target_date"].tolist(),
                    sub["y_true_depth_m"].tolist(),
                    sub["y_pred_depth_m"].tolist(),
                    strict=True,
                )
            ]

    fc = bundle["forecast_map"].get(station_id)
    active_forecasts = None
    if fc is not None and st_record["status"] != "corrupted":
        active_forecasts = {
            "origin_date": fc["origin_date"],
            "current_depth_bgl_m": fc["current_depth_bgl_m"],
            "points": [
                {
                    "horizon": 7,
                    "date": fc["forecast_date_7d"],
                    "pred_depth_m": fc["pred_depth_7d"],
                    "model": fc["model_h7"],
                },
                {
                    "horizon": 14,
                    "date": fc["forecast_date_14d"],
                    "pred_depth_m": fc["pred_depth_14d"],
                    "model": fc["model_h14"],
                },
                {
                    "horizon": 30,
                    "date": fc["forecast_date_30d"],
                    "pred_depth_m": fc["pred_depth_30d"],
                    "model": fc["model_h30"],
                },
            ],
        }

    return {
        "station": st_record,
        "backtest_horizon": valid_h,
        "observed_180d": observed_180d,
        "backtest_comparison": backtest_comparison,
        "active_forecasts": active_forecasts,
    }


@app.post("/v1/predict")
def simulate_scenario(request: Request, body: PredictRequest) -> dict[str, Any]:
    """Run baseline vs shocked 7/14/30d scenario simulation for an active Bengaluru station."""
    bundle = _get_bundle(request)
    cfg_match = next(
        (c for c in bundle["stations_cfg"] if str(c["station_id"]) == body.station_id), None
    )
    if cfg_match is None:
        raise HTTPException(status_code=404, detail=f"Unknown station_id: {body.station_id}")

    health_info = bundle["health_status_map"].get(body.station_id, {})
    status = str(health_info.get("status", "unknown"))
    if status == "corrupted":
        raise HTTPException(
            status_code=422,
            detail=(
                f"Station '{body.station_id}' is marked corrupted (>25% positive raw anomalies) "
                "and is excluded from forecasting."
            ),
        )

    panel_df: pd.DataFrame = bundle["panel_df"]
    st_history = panel_df[panel_df["station_id"] == body.station_id].sort_values("date")
    valid_obs = st_history[st_history["depth_bgl_m"].notna()]
    if valid_obs.empty:
        raise HTTPException(
            status_code=422,
            detail=f"Station '{body.station_id}' has no valid observed readings.",
        )

    latest_row = valid_obs.iloc[-1:].copy()
    origin_date = _to_date(latest_row["date"].iloc[0])
    raw_depth = float(latest_row["depth_bgl_m"].iloc[0])
    current_depth = round(raw_depth, 4)
    district = str(cfg_match.get("district", latest_row["district"].iloc[0]))
    doy = origin_date.timetuple().tm_yday

    st_history_up_to_origin = st_history[st_history["date"] <= origin_date]
    shocked_history = apply_recent_shocks_pd(
        st_history_up_to_origin,
        rainfall_shock_pct=body.rainfall_shock_pct,
        et0_shock_pct=body.et0_shock_pct,
        pumping_shock_pct=body.pumping_shock_pct,
    )
    shocked_latest = shocked_history.iloc[-1:].copy()

    models = bundle["models"]
    naive_model: RuntimeSeasonalNaiveForecaster | None = models.get("seasonal_naive")
    lstm_model: NumpyLSTMForecaster | None = models.get("lstm_numpy")
    lgbm_model: RuntimeLightGBMForecaster | None = models.get("lgbm_delta")

    def _run_suite(hist_df: pd.DataFrame) -> dict[str, float]:
        naive_preds = (
            naive_model.predict_station(body.station_id, district, doy, raw_depth)
            if naive_model is not None
            else None
        )
        p7 = float(naive_preds[7]) if naive_preds is not None else raw_depth
        if lstm_model is not None:
            lstm_preds = lstm_model.predict_station(
                body.station_id, origin_date, raw_depth, hist_df
            )
            p14 = float(lstm_preds[14])
            p30 = float(lstm_preds[30])
        elif naive_preds is not None:
            p14 = float(naive_preds[14])
            p30 = float(naive_preds[30])
        else:
            p14 = raw_depth
            p30 = raw_depth
        return {
            "h7": round(p7, 4),
            "h14": round(p14, 4),
            "h30": round(p30, 4),
            "delta_7d": round(p7 - current_depth, 4),
            "delta_14d": round(p14 - current_depth, 4),
            "delta_30d": round(p30 - current_depth, 4),
        }

    baseline = _run_suite(st_history_up_to_origin)
    scenario = _run_suite(shocked_history)

    lgbm_cmp: dict[str, dict[str, float]] | None = None
    if lgbm_model is not None:
        lgbm_base = lgbm_model.predict_df(latest_row)
        lgbm_scen = lgbm_model.predict_df(shocked_latest)
        lgbm_cmp = {
            "baseline": {
                "h7": round(float(lgbm_base[7][0]), 4),
                "h14": round(float(lgbm_base[14][0]), 4),
                "h30": round(float(lgbm_base[30][0]), 4),
            },
            "scenario": {
                "h7": round(float(lgbm_scen[7][0]), 4),
                "h14": round(float(lgbm_scen[14][0]), 4),
                "h30": round(float(lgbm_scen[30][0]), 4),
            },
        }

    return {
        "station_id": body.station_id,
        "status": status,
        "origin_date": origin_date.isoformat(),
        "current_depth_bgl_m": current_depth,
        "shocks": {
            "rainfall_shock_pct": body.rainfall_shock_pct,
            "et0_shock_pct": body.et0_shock_pct,
            "pumping_shock_pct": body.pumping_shock_pct,
        },
        "baseline": baseline,
        "scenario": scenario,
        "scenario_shift_m": {
            "h7": round(scenario["h7"] - baseline["h7"], 4),
            "h14": round(scenario["h14"] - baseline["h14"], 4),
            "h30": round(scenario["h30"] - baseline["h30"], 4),
        },
        "lgbm_comparison": lgbm_cmp,
    }


@app.get("/v1/drift/summary")
def get_drift_summary(request: Request) -> dict[str, Any]:
    """Return latest seasonality-aware drift and circuit-breaker decision JSON."""
    return _get_bundle(request)["drift_summary"]


@app.get("/v1/drift/report", response_class=FileResponse)
def get_drift_report(request: Request) -> FileResponse:
    """Serve standalone interactive Evidently v0.7+ HTML drift report."""
    html_path: Path = _get_bundle(request)["drift_html_path"]
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="reports/latest_drift.html not found.")
    return FileResponse(path=html_path, media_type="text/html")
