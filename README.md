---
title: Plumbline
emoji: 💧
colorFrom: blue
colorTo: teal
sdk: docker
app_port: 7860
short_description: Bengaluru groundwater telemetry, forecasting, and drift-defense workbench
---

# Plumbline

**Plumbline** is an end-to-end, zero-cost MLOps workbench for **Bengaluru & Karnataka groundwater telemetry, forecasting, sensor health gating, and seasonality-aware drift defense**.

## Hydrogeological & Engineering Principles

- **Strict Sign Normalization**: Internal targets are positive `depth_bgl_m` (meters below ground level, asserted within `0–350 m`). Positive raw NWDP readings (`+1.00 m` error sentinels and polarity-corrupted stations such as `Kannamangala_2`, `Horalagallu`, and `Kanasvadi_1`) are quarantined *before* sign inversion.
- **No Fake Ward Interpolation**: Bengaluru Urban has only 17 telemetric CGWB DWLR stations across 369 GBA wards sitting over a fractured hard-rock aquifer. Per-ward IDW/Kriging choropleths are disabled; forecasts are served at station level and rolled up to the 6 IN-GRES Over-Exploited assessment blocks.
- **Zero Look-Ahead Leakage**: Strictly chronological purged splits (`origin_date + horizon <= cutoff_date`), lagged-only telemetry, and causal rolling Open-Meteo Archive + Forecast meteorological features.
- **Extrapolation Defense**: LightGBM predicts first differences (`delta_depth = depth[t+h] - depth[t]`); PyTorch LSTM models 60-day standardized sequences with learned station embeddings.

## Phase 2 4-Fold Chronological Backtest Summary

Evaluated across 4 rolling-origin folds (`2025-03-15`, `2025-06-15`, `2025-10-01`, `2026-01-15`) over 60-day holdouts (`453,486` predictions):

| Cohort | Horizon | Seasonal-Naive RMSE / NSE | LightGBM-Delta RMSE / NSE | PyTorch LSTM RMSE / NSE | `@champion` Gate |
|---|---|---:|---:|---:|---|
| Bengaluru Urban | 7d | 1.1381 / 0.9898 | 1.2127 / 0.9884 | 1.1187 / 0.9901 | Rejected (<5% vs Naive) |
| Bengaluru Urban | 14d | 1.4929 / 0.9825 | 1.6804 / 0.9779 | **1.4535 / 0.9834** | **`lstm_torch@champion`** (+6.59% BLR cohort) |
| Bengaluru Urban | 30d | 2.8004 / 0.9385 | 2.9006 / 0.9340 | **2.6157 / 0.9464** | **`lstm_torch@champion`** (+15.05% BLR cohort) |
| Karnataka-wide | 30d | 3.3911 / 0.9057 | **2.8774 / 0.9321** | 2.9895 / 0.9267 | — |

## Sensor Health & Seasonality-Aware Drift Circuit Breaker

- **Phase 1 Sensor Gate**: Quarantines `76,072` anomalous readings statewide (`7,819` in Bengaluru) and halts automated retraining (`retrain_halted: true`) when >30% of active Bengaluru Urban stations are `stale`/`stuck`/`corrupted` (currently `35.29%`: 11 `ok`, 5 `stale`, 1 `corrupted`).
- **Phase 3 Evidently v0.7+ Monitor**: Matches the latest 30-day window (`2026-10-28..2026-11-26`) against exact year-over-year calendar windows (`2023–2025`), combining PSI, Wasserstein, and realized residual tracking with the Phase 1 outage circuit breaker.

## Training-vs-Serving Decoupling & Render Free Deployment

To deploy cleanly within **Render Free ($0/mo, 512 MB RAM)** without sacrificing PyTorch, Evidently, or Prefect in offline pipelines:

- **Offline / CI Training & Monitoring**: Full workspace dependencies (`torch`, `evidently`, `prefect`, `mlflow`, `dvc`, `duckdb`, `polars`, `scikit-learn`) run data ingestion, 4-fold backtests, Evidently drift audits, and artifact export (`uv run python -m aquifer_ops.serving.export_bundle`).
- **Lean Serving Container (`Dockerfile`)**: Installs only the `[dependency-groups].serving` slice (`fastapi`, `uvicorn[standard]`, `jinja2`, `numpy`, `pandas`, `pyarrow`, `lightgbm`, `pyyaml`). Live `POST /v1/predict` runs the exported `@champion` LSTM via a zero-Torch pure-NumPy runtime (`src/aquifer_ops/serving/runtime.py` + `artifacts/serving/lstm_champion.npz`) alongside native LightGBM Booster `.txt` files and Bengaluru-scoped `seasonal_naive.json`.
- **Render Blueprint (`render.yaml`)**:
  1. Push this repository to GitHub (or trigger the Render Blueprint directly from `render.yaml`).
  2. In Render, choose **New + -> Blueprint** and select the repository; Render provisions the `plumbline` Free Docker web service (`healthCheckPath: /health`, `autoDeploy: true`) and binds `$PORT` automatically (`--port ${PORT:-7860}`).

## Local & Container Execution

```bash
# Run API & Dashboard locally
uv run uvicorn aquifer_ops.serving.api:app --host 0.0.0.0 --port 7860

# Build & run Docker container
docker build -t plumbline:local .
docker run --rm -p 7860:7860 plumbline:local

# Run full test & lint checks
uv run ruff check .
uv run pytest -q
```
