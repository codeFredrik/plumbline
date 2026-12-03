# Plumbline Engineering Rules

These engineering rules are **non-negotiable** across all phases of Plumbline:

1. **ZERO FABRICATED DATA**: Never invent synthetic groundwater readings or mock station coordinates in production pipelines. Unit tests may use small explicit fixtures under `tests/fixtures/` only.
2. **SIGN NORMALIZATION**: All internal groundwater depths MUST be stored as positive `depth_bgl_m` (meters below ground level). NWDP CGWB 6-hourly CSVs use negative meters (multiply by -1); CGWB manual quarterly CSVs use positive meters. Always assert `0 <= depth_bgl_m <= 350`.
3. **NO FAKE WARD INTERPOLATION**: Bengaluru Urban has only ~13 live CGWB telemetric DWLR stations. Never generate an IDW or Kriging per-ward choropleth. Serve station-level forecasts rolled up to the 6 CGWB assessment blocks and IISc stress-ward proximity tags.
4. **ZERO LOOK-AHEAD LEAKAGE**: Time-series splits must be strictly chronological. Never use realized future rainfall or ET0 as test-time forecast features; use Open-Meteo Historical Forecast / Single Runs or lagged-only features.
5. **MODEL EXTRAPOLATION RULE**: Tree models (LightGBM) MUST predict depth differences (`delta_depth = depth[t+h] - depth[t]`), never raw depth levels. PyTorch LSTM is the sequence challenger.
6. **PROMOTION GATE**: Never promote a model to MLflow `@champion` unless it beats the Seasonal-Naive baseline on Bengaluru-cohort RMSE by >=5% and achieves NSE > 0.70.
7. **TOOLING**: Use `uv`, Polars/Pandas + DuckDB + Parquet, Pandera for ingestion validation, Evidently v0.7+ (`from evidently import Report, DataDriftPreset, ValueDrift`) with year-over-year calendar windowing. Always run `uv run ruff check .` and `uv run pytest -q` before finishing any task.

## Empirical Findings (Phase 0)

- **RAW POSITIVE ANOMALY QUARANTINE**: Quarantine all raw NWDP readings where `raw_value > 0` (including the recurring `+1.00 m` CGWB error sentinel and polarity-corrupted stations like `Kannamangala_2` and `Kanasvadi_1`) BEFORE sign inversion (`depth_bgl_m = -1 * raw_value`). Never take `abs()` blindly.
- **INDIA-WRIS DISTRICT NAMING & TLS**: India-WRIS API uses `Bangalore Urban` / `Bangalore Rural` (not `Bengaluru`) and requires `ssl.create_default_context()` on Windows.
- **OPEN-METEO ARCHIVE LAG & STITCHING**: Open-Meteo Archive has a ~5-day lag; stitch Archive + Forecast (`past_days=7`, `forecast_days=16`) for gap-free daily weather.
