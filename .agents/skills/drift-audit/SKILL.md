---
name: drift-audit
description: Run seasonality-aware Evidently v0.7+ covariate/prediction drift checks, realized residual concept-drift tracking, and the Phase 1 sensor-outage circuit-breaker handshake.
---

# Drift & Retrain Decision Audit

## 1. Run Monitoring via DVC or Module CLI
```powershell
uv run dvc repro drift_monitor
```
Or invoke directly:
```powershell
uv run python -m aquifer_ops.monitoring
```

## 2. Thresholds (`configs/drift.yaml`)
- **Year-over-Year Calendar Window**: Latest `30` calendar days vs. the exact same 30-day day-of-year window across all prior years.
- **Covariate Drift (`DataDriftPreset(method="psi")`)**:
  - `PSI >= 0.20` (`psi_warning`): warning only.
  - `PSI >= 0.25` (`psi_retrain`): triggers retraining.
- **Prediction Drift**: `ValueDrift(column="pred_depth_14m", method="wasserstein")`.
- **Concept Drift (`residual_tracker.py`)**:
  - `rolling_rmse_ratio > 1.25` vs. Phase 2 Bengaluru-cohort baseline RMSE (`seasonal_naive` for `h=7`, `lstm_torch` for `h=14, 30`).
  - `directional_bias_m > +1.0 m` (`mean(y_true - y_pred)` > `+1.0 m`, indicating systematic under-prediction of drawdown).
- **Circuit Breaker Handshake**: Reads `reports/phase1_sensor_health.json` (`retrain_halted`). If drift triggers retraining while `retrain_halted == True`, emits `drift_detected: true`, `retrain_blocked_by_circuit_breaker: true`, and `should_retrain: false`.

## 3. Run Sensitivity Tests & Inspect Outputs
```powershell
uv run pytest tests/test_drift_sensitivity.py -q
uv run ruff check .
```
Inspect `reports/latest_drift.json` and open `reports/latest_drift.html`.
