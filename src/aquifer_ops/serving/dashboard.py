"""Dashboard context builder and Jinja2 template renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))


def render_dashboard(request: Request, bundle: dict[str, Any]) -> HTMLResponse:
    """Render the light-themed interactive Bengaluru groundwater stress dashboard."""
    drift = bundle["drift_summary"]
    health = bundle["sensor_health"]
    backtest = bundle["backtest_report"]
    urban_counts = health["station_health"]["bengaluru_urban"]["status_counts"]

    context = {
        "request": request,
        "urban_counts": urban_counts,
        "urban_outage_pct": health.get("bengaluru_urban_outage_pct"),
        "circuit_breaker_threshold_pct": float(
            health.get("bengaluru_urban_circuit_breaker_threshold_pct", 30.0)
        ),
        "dataset_max_ts": health.get("dataset_max_ts", "")[:10],
        "retrain_halted": bool(health.get("retrain_halted", False)),
        "drift_detected": bool(drift.get("drift_detected", False)),
        "retrain_blocked": bool(drift.get("retrain_blocked_by_circuit_breaker", False)),
        "drift_reasons": drift.get("reasons", []),
        "models_used": bundle["forecasts_payload"].get("models_used", {}),
        "mlflow_run_ids": backtest.get("mlflow", {}).get("run_ids", {}),
        "backtest_cohort": backtest.get("cohort_metrics", {}),
        "promotion_gates": backtest.get("promotion_gates", {}),
    }
    return templates.TemplateResponse(request, "index.html", context)
