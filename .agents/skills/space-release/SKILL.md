---
name: space-release
description: Export slim serving artifacts, build and smoke-test the multi-stage Docker container, and deploy Plumbline to Hugging Face Spaces via the hf CLI.
---

# Hugging Face Spaces Release Runbook

## 1. Export Compact Serving Artifacts
```powershell
uv run python -m aquifer_ops.serving.export_bundle
```
Generates compact runtime slices under `artifacts/serving/` (`bengaluru_panel_recent.parquet`, `bengaluru_backtest_recent.parquet`, `models.pkl`) so the container stays lightweight without bundling raw NWDP CSVs or the full Karnataka training panel.

## 2. Build & Smoke-Test Multi-Stage Docker Image
```powershell
docker build -t plumbline:local .
docker images plumbline:local
docker run -d --name plumbline-smoke -p 7860:7860 plumbline:local
```
Verify live endpoints:
```powershell
curl -sf http://127.0.0.1:7860/health
curl -sf "http://127.0.0.1:7860/v1/stations/bengaluru"
curl -sf -X POST http://127.0.0.1:7860/v1/predict `
  -H "Content-Type: application/json" `
  -d '{"station_id":"Hebbal2_2","rainfall_shock_pct":-30,"et0_shock_pct":0,"pumping_shock_pct":0}'
docker rm -f plumbline-smoke
```

## 3. Deploy to Hugging Face Spaces (Docker SDK, 16 GB Free CPU Basic)
```powershell
hf auth whoami
hf repo create plumbline --type space --space_sdk docker
hf upload <your-hf-username>/plumbline . . --repo-type space
```
Or push via git remote (`https://huggingface.co/spaces/<your-hf-username>/plumbline`) and let `.github/workflows/weekly_drift_ct.yml` trigger Space restarts on verified `@champion` promotions.
