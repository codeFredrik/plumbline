---
name: backtest-gate
description: Verify zero look-ahead leakage, build the global causal feature panel, run the 4-fold chronological backtest (Seasonal-Naive, LightGBM-Delta, PyTorch LSTM), and audit MLflow @champion promotion gates.
---

# Backtest & MLflow Promotion Gate Verification

## 1. Run Leakage & Unit Tests
```powershell
uv run pytest -q
```
Specifically verifies `tests/test_no_leakage.py`:
- Mutating `depth_bgl_m` or `precipitation_sum` for dates `> t` causes zero change in any engineered feature at date `<= t`.
- `chronological_purged_split` purges all training rows where `origin_date + horizon > cutoff_date`.
- Corrupted stations are excluded and target columns are never forward-filled.

## 2. Build Global Causal Panel & Run 4-Fold Backtest via DVC
```powershell
uv run dvc repro build_panel train_backtest
```
Or run directly:
```powershell
uv run python -m aquifer_ops.features.panel_builder
uv run python -m aquifer_ops.models.backtest
```

## 3. Audit MLflow Registry & Promotion Gate Verdicts
Promotion to `@champion` on `aquifer-blr-h{7,14,30}` requires BOTH:
1. Bengaluru-cohort (`is_bengaluru == 1`) RMSE improvement `>= 5.0%` over `seasonal_naive`.
2. Bengaluru-cohort `NSE > 0.70`.

Inspect `reports/phase2_backtest.json` and `mlflow.db`:
```powershell
uv run python -c "
import json
r = json.loads(open('reports/phase2_backtest.json').read())
print(json.dumps(r['promotion_gates'], indent=2))
print(json.dumps(r['mlflow'], indent=2))
"
```
