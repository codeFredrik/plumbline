# Plumbline

**Bengaluru Groundwater Telemetry, Forecasting & Seasonality-Aware Drift Workbench**

Live Workbench: [https://plumbline.onrender.com](https://plumbline.onrender.com)

![Plumbline Workbench](docs/workbench_preview.png)

## System Overview & Hydrogeological Grounding

**Plumbline** (`aquifer_ops`) forecasts 7-, 14-, and 30-day groundwater depth across **17 CGWB telemetric DWLR stations** in Bengaluru Urban (plus **15 Bangalore Rural buffer stations**, `32` Bengaluru stations total), trained on a statewide Karnataka panel (`394` stations).

- **Positive Depth Normalization**: All internal depths are stored as positive `depth_bgl_m` (meters below ground level, asserted within `0–350 m`). Raw NWDP negative meter conventions are inverted (`depth_bgl_m = -1 * raw_value`) only *after* quarantining positive raw error sentinels (`+1.00 m`) and polarity-corrupted stations (such as `Kannamangala_2`, `Horalagallu`, and `Kanasvadi_1`).
- **No Synthetic Ward Interpolation**: Bengaluru Urban sits atop a fractured crystalline granite-gneiss aquifer where neighboring borewells intersect disconnected fractures and only 17 telemetric DWLRs cover 369 GBA wards. Per-ward IDW or Kriging choropleths are intentionally disabled; predictions are served strictly at station level and aggregated to the **6 official CGWB IN-GRES Over-Exploited assessment blocks**:
  - `Bangalore East` (`395.0%` IN-GRES extraction; Whitefield / Mahadevapura periphery stress belt)
  - `Bangalore City` (`242.1%` IN-GRES extraction; urban core)
  - `Bangalore North` (Hebbal / IISc / Dasanapura gradient)
  - `Bangalore South` (Electronic City / Singasandra / Bannerghatta corridor)
  - `Yelahanka` (Northern peri-urban growth belt)
  - `Anekal` (Southern industrial / peri-urban belt)
- **Zero Look-Ahead Leakage**: Enforces chronological purged splits (`origin_date + horizon <= cutoff_date`) with lagged-only telemetry and causal Open-Meteo Archive + Forecast rolling meteorological windows.

## Architecture & Training-vs-Serving Decoupling

Plumbline separates heavyweight offline training/monitoring from an ultra-lean container runtime built for **Render Free ($0/mo, 512 MB RAM)**:

```text
Offline / CI Pipeline (Full Workspace)
  CGWB NWDP + India-WRIS + Open-Meteo
    -> Pandera Sensor Validation & Quarantine Gate
    -> DuckDB / Polars Causal Feature Store
    -> 4-Fold Purged Backtest & MLflow @champion Registry
    -> Evidently v0.7+ Calendar-Matched Drift Monitor
    -> export_bundle.py (Pure-NumPy LSTM .npz + LightGBM .txt + Seasonal-Naive .json)

Live Serving Container (Dockerfile -> Render Free)
  [dependency-groups].serving + libgomp1 (Zero torch, evidently, prefect, mlflow, dvc, polars)
    -> FastAPI + Jinja2 Broadsheet UI & Interactive Stress Simulator
    -> Measured live worker footprint: 183.73 MB RSS (203.30 MB peak RSS)
```

## Horizon-Routed Forecasting Models

Evaluated across 4 chronological rolling-origin folds (`2025-03-15`, `2025-06-15`, `2025-10-01`, `2026-01-15`) over 60-day holdouts (`453,486` predictions). Models are promoted to `@champion` only if they beat the Seasonal-Naive baseline on Bengaluru-cohort RMSE by >=5% and achieve NSE > 0.70:

| Horizon | Active Serving Route | Seasonal-Naive (BLR Urban RMSE / NSE) | LightGBM-Delta (BLR Urban RMSE / NSE) | PyTorch LSTM (BLR Urban RMSE / NSE) | Promotion Gate Outcome |
|---|---|---:|---:|---:|---|
| `7d` (`h7`) | `seasonal_naive` | `1.1381 / 0.9898` | `1.2127 / 0.9884` | `1.1187 / 0.9901` | ML rejected (<5% improvement over Naive) |
| `14d` (`h14`) | `lstm_torch@champion` (NumPy runtime) | `1.4929 / 0.9825` | `1.6804 / 0.9779` | `1.4535 / 0.9834` | Promoted (+6.59% Bengaluru-cohort RMSE gain) |
| `30d` (`h30`) | `lstm_torch@champion` (NumPy runtime) | `2.8004 / 0.9385` | `2.9006 / 0.9340` | `2.6157 / 0.9464` | Promoted (+15.05% Bengaluru-cohort RMSE gain) |

At inference time, `POST /v1/predict` also computes **LightGBM-Delta** challenger comparisons alongside an interactive **60-day stress scenario simulator** (`rainfall_shock_pct`, `et0_shock_pct`, `pumping_shock_pct`) using exact-parity NumPy LSTM weights (`max abs diff < 1e-3 m` vs. PyTorch).

## Seasonality-Aware Drift & Outage Circuit Breaker

- **Calendar-Matched Drift Engine**: Uses **Evidently v0.7+** to compare the latest 30-day window (`2026-10-28` to `2026-11-26`) against matched year-over-year historical windows (`2023–2025`), monitoring covariate PSI and Wasserstein distance across `precip_sum_30`, `et0_sum_30`, `daily_range_m`, and `soil_moisture_14`, plus realized residual RMSE ratios and directional drawdown bias.
- **Sensor-Outage Circuit Breaker**: Phase 1 validation quarantines `76,072` anomalous readings statewide (`7,819` in Bengaluru). Automated continuous retraining is halted (`retrain_halted: true`) whenever more than **30.0%** of Bengaluru Urban stations are `stale`, `stuck`, or `corrupted` (currently `35.29%`: `11 ok`, `5 stale`, `1 corrupted`), preventing telemetry outages from triggering spurious retraining.

## REST API Endpoints

| Method & Path | Purpose |
|---|---|
| `GET /` | Interactive Plumbline telemetry, hydrograph, simulator, and drift workbench UI |
| `GET /health` | Service status, active horizon models, MLflow run IDs, and circuit-breaker state |
| `GET /v1/stations/bengaluru` | Station-level forecasts and 6 CGWB block rollups (`?include_rural=true` for 32 stations) |
| `GET /v1/stations/{station_id}/history` | Latest 180-day observed depth, backtest model traces, and 7/14/30d forecast trajectory |
| `POST /v1/predict` | Baseline vs. shocked 7/14/30d scenario inference (`rainfall_shock_pct`, `et0_shock_pct`, `pumping_shock_pct`) |
| `GET /v1/drift/summary` | JSON payload of calendar-matched PSI, Wasserstein metrics, residual audit, and gate verdict |
| `GET /v1/drift/report` | Standalone interactive Evidently v0.7+ HTML report |

## Local Development & Testing

```bash
# Install full dev/training environment
uv sync

# Run API & Dashboard locally
uv run uvicorn aquifer_ops.serving.api:app --host 127.0.0.1 --port 7860

# Run linter and full test suite
uv run ruff check .
uv run pytest -q

# Build & run lean serving container (Render / HF Spaces compatible)
docker build -t plumbline:local .
docker run --rm --memory=512m -e PORT=10000 -p 10000:10000 plumbline:local
```
