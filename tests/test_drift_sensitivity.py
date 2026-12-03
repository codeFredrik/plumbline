"""Sensitivity tests for Phase 3 YoY Evidently drift, residual tracker, and circuit breaker."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from aquifer_ops.monitoring.decision import run_monitoring_pipeline
from aquifer_ops.monitoring.evidently_drift import split_yoy_calendar_windows


def _make_seasonal_panel_and_predictions(
    *,
    shock_drawdown_m: float = 0.0,
    shock_precip_factor: float = 1.0,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build deterministic multi-year seasonal Bengaluru panel + realized predictions."""
    rng = np.random.default_rng(42)
    stations = ["Stn_A", "Stn_B", "Stn_C", "Stn_D"]

    panel_rows: list[dict[str, object]] = []
    pred_rows: list[dict[str, object]] = []

    # Create exact 30-day Oct-Nov windows across 2024, 2025 (reference), and 2026 (current)
    for year in (2024, 2025, 2026):
        is_current = year == 2026
        start = date(year, 10, 28)
        for day_offset in range(30):
            d = start + timedelta(days=day_offset)
            for st_idx, sid in enumerate(stations):
                base_depth = 10.0 + st_idx * 1.5 + 0.1 * np.sin(day_offset / 5.0)
                precip = float(45.0 + rng.normal(0.0, 5.0))
                et0 = float(95.0 + rng.normal(0.0, 4.0))
                daily_range = float(0.25 + abs(rng.normal(0.0, 0.05)))
                soil = float(0.32 + rng.normal(0.0, 0.01))

                if is_current:
                    precip = max(0.0, precip * shock_precip_factor)
                    if shock_precip_factor < 0.5:
                        soil = max(0.08, soil - 0.18)
                        et0 = et0 + 40.0
                    actual_depth = base_depth + shock_drawdown_m
                else:
                    actual_depth = base_depth

                pred_depth = base_depth + float(rng.normal(0.0, 0.2))

                panel_rows.append(
                    {
                        "station_id": sid,
                        "date": d,
                        "is_bengaluru": 1,
                        "depth_bgl_m": actual_depth,
                        "precip_sum_30": precip,
                        "et0_sum_30": et0,
                        "daily_range_m": daily_range,
                        "soil_moisture_14": soil,
                        "pred_depth_14m": pred_depth,
                    }
                )

                if is_current:
                    for h, model_name in ((7, "seasonal_naive"), (14, "lstm_torch"), (30, "lstm_torch")):
                        pred_rows.append(
                            {
                                "station_id": sid,
                                "horizon": h,
                                "model": model_name,
                                "is_bengaluru": 1,
                                "target_date": d,
                                "y_true_depth_m": actual_depth,
                                "y_pred_depth_m": pred_depth,
                                "residual_m": pred_depth - actual_depth,
                            }
                        )

    return pl.DataFrame(panel_rows), pl.DataFrame(pred_rows)


def test_normal_seasonal_consistency_does_not_retrain(tmp_path: Path) -> None:
    """Scenario (a): Current window matching YoY seasonal baseline triggers no retrain."""
    panel_df, preds_df = _make_seasonal_panel_and_predictions(
        shock_drawdown_m=0.0, shock_precip_factor=1.0
    )
    decision = run_monitoring_pipeline(
        panel_df=panel_df,
        predictions_df=preds_df,
        sensor_health_report={"retrain_halted": False, "bengaluru_urban_outage_pct": 5.0},
        baseline_rmse={7: 1.5, 14: 2.0, 30: 3.0},
        html_report_path=tmp_path / "normal.html",
        json_report_path=tmp_path / "normal.json",
    )
    assert decision["drift_detected"] is False
    assert decision["should_retrain"] is False
    assert decision["retrain_blocked_by_circuit_breaker"] is False
    assert (tmp_path / "normal.html").exists()


def test_drought_and_pumping_shock_triggers_retrain(tmp_path: Path) -> None:
    """Scenario (b): +2.5 m drawdown shock + severe rainfall deficit triggers retrain."""
    panel_df, preds_df = _make_seasonal_panel_and_predictions(
        shock_drawdown_m=2.5, shock_precip_factor=0.05
    )
    decision = run_monitoring_pipeline(
        panel_df=panel_df,
        predictions_df=preds_df,
        sensor_health_report={"retrain_halted": False, "bengaluru_urban_outage_pct": 10.0},
        baseline_rmse={7: 1.5, 14: 2.0, 30: 3.0},
        html_report_path=tmp_path / "shock.html",
        json_report_path=tmp_path / "shock.json",
    )
    assert decision["drift_detected"] is True
    assert decision["should_retrain"] is True
    assert decision["retrain_blocked_by_circuit_breaker"] is False
    assert decision["directional_bias_m"] > 1.0
    assert decision["rolling_rmse_ratio"] > 1.25
    assert "precip_sum_30" in decision["drifted_features"]


def test_circuit_breaker_blocks_retrain_under_shock(tmp_path: Path) -> None:
    """Scenario (c): Under +2.5 m shock with retrain_halted=True, retrain is blocked."""
    panel_df, preds_df = _make_seasonal_panel_and_predictions(
        shock_drawdown_m=2.5, shock_precip_factor=0.05
    )
    decision = run_monitoring_pipeline(
        panel_df=panel_df,
        predictions_df=preds_df,
        sensor_health_report={"retrain_halted": True, "bengaluru_urban_outage_pct": 35.29},
        baseline_rmse={7: 1.5, 14: 2.0, 30: 3.0},
        html_report_path=tmp_path / "blocked.html",
        json_report_path=tmp_path / "blocked.json",
    )
    assert decision["drift_detected"] is True
    assert decision["should_retrain"] is False
    assert decision["retrain_blocked_by_circuit_breaker"] is True
    assert any("circuit breaker" in r.lower() for r in decision["reasons"])


def test_yoy_calendar_wraparound_windowing() -> None:
    """YoY calendar windowing cleanly handles Dec->Jan year-boundary wrap-around."""
    rows = []
    for start_d in (date(2024, 12, 15), date(2025, 12, 15)):
        for i in range(40):
            rows.append({"station_id": "S1", "date": start_d + timedelta(days=i), "val": float(i)})
    df = pl.DataFrame(rows)
    cur, ref, meta = split_yoy_calendar_windows(df, window_days=30, current_end=date(2026, 1, 18))
    assert meta["current"]["start"] == "2025-12-20"
    assert meta["current"]["end"] == "2026-01-18"
    assert meta["reference"]["windows"] == [{"start": "2024-12-20", "end": "2025-01-18"}]
    assert cur.height == 30
    assert ref.height == 30
