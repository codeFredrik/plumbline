---
name: ingest-verify
description: Run and verify AquiferOps-BLR Phase 1 data ingestion (NWDP, India-WRIS, Open-Meteo), Pandera schema validation, sensor health scoring, and DVC pipeline reproducibility.
---

# Ingestion & Validation Verification Procedure

## 1. Run Full Reproducible Pipeline via DVC
```powershell
uv run dvc repro
```
This runs two stages defined in `dvc.yaml`:
1. `ingest`: Runs `aquifer_ops.ingest` (`nwdp_loader` + `open_meteo --scope bengaluru`), producing `data/interim/telemetry_6h.parquet`, `data/interim/quarantine_ingest.parquet`, and `data/interim/weather_daily.parquet`.
2. `validate`: Runs `aquifer_ops.validation.sensor_health`, enforcing Pandera schemas, quarantining unphysical 6h (`>5.0 m`) and daily (`>8.0 m`) jumps, scoring station health (`ok`, `stale`, `stuck`, `corrupted`), evaluating the >30% Bengaluru Urban outage circuit breaker, and writing curated Parquet tables, `data/curated/aquifer.duckdb`, and `reports/phase1_sensor_health.json`.

## 2. Live India-WRIS Smoke Test
```powershell
uv run python -m aquifer_ops.ingest.wris_client --smoke-test
```
Verifies connectivity to `POST https://indiawris.gov.in/Dataset/Ground Water Level` with `verify=ssl.create_default_context()` and `districtName="Bangalore Urban"`.

## 3. Run Unit Tests & Linter
```powershell
uv run pytest -q
uv run ruff check .
```

## 4. Inspect Curated DuckDB & Sensor Health Report
```powershell
uv run python -c "
import json, duckdb
print(json.dumps(json.loads(open('reports/phase1_sensor_health.json').read()), indent=2))
con = duckdb.connect('data/curated/aquifer.duckdb', read_only=True)
print(con.sql('SHOW TABLES').fetchall())
"
```
