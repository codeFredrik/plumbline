"""FastAPI endpoint and dashboard rendering tests for AquiferOps-BLR."""

from __future__ import annotations

import re

from fastapi.testclient import TestClient

from aquifer_ops.serving.api import app

EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u27BF"
    "]",
    flags=re.UNICODE,
)


def test_health_endpoint() -> None:
    """GET /health returns active models, run IDs, and circuit-breaker status."""
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["active_models"]["h7"] == "seasonal_naive"
    assert "lstm_torch" in data["active_models"]["h14"]
    assert "lstm_torch" in data["active_models"]["h30"]
    assert "mlflow_run_ids" in data
    assert data["circuit_breaker_halted"] is True


def test_bengaluru_stations_and_include_rural() -> None:
    """GET /v1/stations/bengaluru returns 17 Urban stations (32 with include_rural=true)."""
    with TestClient(app) as client:
        urban_resp = client.get("/v1/stations/bengaluru")
        all_resp = client.get("/v1/stations/bengaluru?include_rural=true")

    assert urban_resp.status_code == 200
    u_data = urban_resp.json()
    assert u_data["count"] == 17
    assert len(u_data["blocks"]) == 6
    assert "IDW" in u_data["hydrogeological_note"]

    kanna = next(s for s in u_data["stations"] if s["station_id"] == "Kannamangala_2")
    assert kanna["status"] == "corrupted"
    assert kanna["pred_depth_30d"] is None

    hebbal = next(s for s in u_data["stations"] if s["station_id"] == "Hebbal2_2")
    assert hebbal["status"] == "ok"
    assert hebbal["pred_depth_30d"] is not None

    assert all_resp.status_code == 200
    assert all_resp.json()["count"] == 32


def test_station_history_endpoint() -> None:
    """GET /v1/stations/Hebbal2_2/history returns 180d history, backtests, and forecasts."""
    with TestClient(app) as client:
        resp = client.get("/v1/stations/Hebbal2_2/history")
        missing = client.get("/v1/stations/NonExistent_999/history")

    assert resp.status_code == 200
    data = resp.json()
    assert len(data["observed_180d"]) > 0
    assert len(data["observed_180d"]) <= 180
    assert set(data["backtest_comparison"].keys()) == {
        "seasonal_naive",
        "lgbm_delta",
        "lstm_torch",
    }
    assert len(data["active_forecasts"]["points"]) == 3
    assert missing.status_code == 404


def test_predict_scenario_and_corrupted_rejection() -> None:
    """POST /v1/predict returns baseline vs scenario for Hebbal2_2 and 422 for Kannamangala_2."""
    with TestClient(app) as client:
        ok_resp = client.post(
            "/v1/predict",
            json={
                "station_id": "Hebbal2_2",
                "rainfall_shock_pct": -30.0,
                "et0_shock_pct": 0.0,
                "pumping_shock_pct": 0.0,
            },
        )
        bad_resp = client.post(
            "/v1/predict",
            json={
                "station_id": "Kannamangala_2",
                "rainfall_shock_pct": -30.0,
                "et0_shock_pct": 0.0,
                "pumping_shock_pct": 0.0,
            },
        )

    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["station_id"] == "Hebbal2_2"
    assert "h7" in body["baseline"] and "h30" in body["scenario"]
    assert "h30" in body["scenario_shift_m"]
    assert bad_resp.status_code == 422


def test_drift_and_dashboard_routes() -> None:
    """GET /v1/drift/summary, /v1/drift/report, and / return valid responses."""
    with TestClient(app) as client:
        sum_resp = client.get("/v1/drift/summary")
        rep_resp = client.get("/v1/drift/report")
        dash_resp = client.get("/")

    assert sum_resp.status_code == 200
    assert sum_resp.json()["html_report_path"] == "reports/latest_drift.html"
    assert rep_resp.status_code == 200
    assert "text/html" in rep_resp.headers["content-type"]
    assert dash_resp.status_code == 200
    assert "PLUMBLINE" in dash_resp.text
    assert "/v1/drift/report" in dash_resp.text


def test_redesigned_workbench_assets_and_anti_slop_guards() -> None:
    """Redesigned dashboard and static CSS/JS serve cleanly with zero emojis and reversed Y-axis."""
    with TestClient(app) as client:
        html_resp = client.get("/")
        css_resp = client.get("/static/workbench.css")
        js_resp = client.get("/static/workbench.js")

    assert html_resp.status_code == 200
    assert css_resp.status_code == 200
    assert js_resp.status_code == 200

    html = html_resp.text
    css = css_resp.text
    js = js_resp.text

    # Zero emojis anywhere in HTML, CSS, or JS
    assert not EMOJI_PATTERN.search(html), "Emoji found in dashboard HTML"
    assert not EMOJI_PATTERN.search(css), "Emoji found in workbench CSS"
    assert not EMOJI_PATTERN.search(js), "Emoji found in workbench JS"

    # Required presets & inverted hydrogeological Y-axis
    assert "2026 Deficit (-30% Rain)" in html
    assert "Peak Summer (+25% ET0, +40% Pump)" in html
    assert "Strong Monsoon (+30% Rain)" in html
    assert 'data-preset="reset"' in html
    assert 'autorange: "reversed"' in js
    assert "--bg-canvas: #F4F1EA" in css
    assert "--accent-water: #1D4E5F" in css


def test_ui_layout_parity_and_regression_guards() -> None:
    """Verify 5-column leaderboard, 30.0% circuit-breaker threshold, cache busting, and CSS parity."""
    with TestClient(app) as client:
        html_resp = client.get("/")
        css_resp = client.get("/static/workbench.css?v=5.8")
        js_resp = client.get("/static/workbench.js?v=5.8")

    assert html_resp.status_code == 200
    assert css_resp.status_code == 200
    assert js_resp.status_code == 200

    html = html_resp.text
    css = css_resp.text

    # Cache-busting query strings present
    assert "/static/workbench.css?v=5.8" in html
    assert "/static/workbench.js?v=5.8" in html

    # Leaderboard thead has exactly 5 <th> columns
    lb_match = re.search(
        r'<table class="leaderboard-table">\s*<thead>\s*<tr>(.*?)</tr>\s*</thead>',
        html,
        flags=re.DOTALL,
    )
    assert lb_match is not None, "Leaderboard table <thead> not found"
    th_cols = re.findall(r"<th\b[^>]*>.*?</th>", lb_match.group(1), flags=re.DOTALL)
    assert len(th_cols) == 5, f"Expected 5 leaderboard <th> columns, got {len(th_cols)}"

    # Circuit-breaker banner displays 30.0% threshold, never 40% / 40.0%
    cb_match = re.search(
        r'<section[^>]*aria-label="Retrain circuit breaker status"[^>]*>(.*?)</section>',
        html,
        flags=re.DOTALL,
    )
    assert cb_match is not None, "Circuit-breaker section not found"
    cb_html = cb_match.group(1)
    assert "30.0%" in cb_html
    assert "40%" not in cb_html
    assert "40.0%" not in cb_html

    # Key layout classes in index.html are explicitly defined in workbench.css
    for cls_name in (".masthead", ".briefing-grid", ".drift-grid", ".evidently-drawer"):
        assert cls_name in css, f"Missing CSS selector {cls_name} in workbench.css"


def test_numpy_lstm_serving_parity_on_hebbal2_2() -> None:
    """Zero-Torch NumpyLSTMForecaster matches PyTorch LSTMDeltaForecaster within 1e-3 m."""
    import pickle
    from pathlib import Path

    import pandas as pd
    import polars as pl

    from aquifer_ops.serving.runtime import NumpyLSTMForecaster, apply_recent_shocks_pd

    serving_dir = Path("artifacts/serving")
    with (serving_dir / "models.pkl").open("rb") as fh:
        bundle_models = pickle.load(fh)
    torch_lstm = bundle_models["lstm_torch"]
    numpy_lstm = NumpyLSTMForecaster.load(serving_dir)

    panel_pl = (
        pl.read_parquet(serving_dir / "bengaluru_panel_recent.parquet")
        .filter(pl.col("station_id") == "Hebbal2_2")
        .with_columns(pl.col("date").cast(pl.Date))
        .sort("date")
    )
    latest_pl = panel_pl.filter(pl.col("depth_bgl_m").is_not_null()).tail(1)
    origin_date = latest_pl["date"][0]
    raw_depth = float(latest_pl["depth_bgl_m"][0])
    hist_pl = panel_pl.filter(pl.col("date") <= origin_date)

    hist_pd = hist_pl.to_pandas()
    hist_pd["date"] = pd.to_datetime(hist_pd["date"]).dt.date

    # Baseline parity check
    torch_base = torch_lstm.predict(latest_pl, history_panel=hist_pl)
    numpy_base = numpy_lstm.predict_station("Hebbal2_2", origin_date, raw_depth, hist_pd)
    for h in (7, 14, 30):
        diff = abs(float(torch_base[h][0]) - float(numpy_base[h]))
        assert diff < 1e-3, f"Baseline parity mismatch at h={h}: diff={diff}"

    # Shocked (-30% rain, +25% ET0, +40% pumping) parity check
    shocked_pd = apply_recent_shocks_pd(hist_pd, -30.0, 25.0, 40.0)
    shocked_pl = pl.from_pandas(shocked_pd).with_columns(pl.col("date").cast(pl.Date))
    torch_scen = torch_lstm.predict(shocked_pl.tail(1), history_panel=shocked_pl)
    numpy_scen = numpy_lstm.predict_station("Hebbal2_2", origin_date, raw_depth, shocked_pd)
    for h in (7, 14, 30):
        diff = abs(float(torch_scen[h][0]) - float(numpy_scen[h]))
        assert diff < 1e-3, f"Scenario parity mismatch at h={h}: diff={diff}"


