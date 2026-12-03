"""Tests for Phase 4 Prefect flows, POSIX drift report paths, and GitHub Actions YAML."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from aquifer_ops.flows.prefect_train_promote import aquifer_train_promote_flow
from aquifer_ops.monitoring.decision import evaluate_retrain_decision


def test_prefect_train_promote_skips_when_should_retrain_false(tmp_path: Path) -> None:
    """prefect_train_promote must exit cleanly without training when should_retrain=False."""
    drift_json = tmp_path / "latest_drift.json"
    drift_json.write_text(
        json.dumps(
            {
                "drift_detected": True,
                "should_retrain": False,
                "retrain_blocked_by_circuit_breaker": True,
                "reasons": ["Retrain blocked by circuit breaker"],
            }
        ),
        encoding="utf-8",
    )
    result = aquifer_train_promote_flow(force=False, drift_report_path=drift_json)
    assert result["status"] == "skipped"
    assert result["retrained"] is False
    assert result["retrain_blocked_by_circuit_breaker"] is True


def test_decision_writes_posix_forward_slashes_for_html_report_path() -> None:
    """decision.py must normalize html_report_path to POSIX forward slashes."""
    evidently_res = {
        "window_meta": {
            "current": {"start": "2026-10-28", "end": "2026-11-26", "rows": 100},
            "reference": {"windows": [], "rows": 200},
        },
        "drifted_features": [],
        "warning_features": [],
        "feature_psi": {"precip_sum_30": 0.05},
        "feature_wasserstein": {"precip_sum_30": 0.02},
        "prediction_wasserstein": 0.03,
        "covariate_drift_retrain": False,
        "psi_warning_threshold": 0.20,
        "psi_retrain_threshold": 0.25,
        "html_report_path": "reports\\latest_drift.html",
    }
    residual_res = {
        "window_start": "2026-03-17",
        "window_end": "2026-04-15",
        "window_days": 30,
        "rolling_rmse_ratio": 0.5,
        "directional_bias_m": 0.1,
        "rmse_ratio_retrain_threshold": 1.25,
        "directional_bias_retrain_threshold_m": 1.0,
        "rmse_ratio_breached": False,
        "directional_bias_breached": False,
        "concept_drift_detected": False,
        "by_horizon": {},
    }
    decision = evaluate_retrain_decision(
        evidently_res=evidently_res,
        residual_res=residual_res,
        sensor_health_report={"retrain_halted": False, "bengaluru_urban_outage_pct": 10.0},
    )
    assert decision["html_report_path"] == "reports/latest_drift.html"
    assert "\\" not in decision["html_report_path"]


def test_github_actions_workflows_valid_yaml_and_structure() -> None:
    """All 3 GitHub Actions YAML workflows must parse cleanly with required jobs/triggers."""
    wf_dir = Path(".github/workflows")
    expected = ("ci.yml", "daily_ingest.yml", "weekly_drift_ct.yml")
    for name in expected:
        path = wf_dir / name
        assert path.exists(), f"Missing workflow {path}"
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        # PyYAML parses unquoted `on:` as boolean True unless quoted
        on_section = parsed.get("on") if "on" in parsed else parsed.get(True)
        assert isinstance(on_section, dict) and len(on_section) > 0
        assert isinstance(parsed.get("jobs"), dict) and len(parsed["jobs"]) == 1

    ci_parsed = yaml.safe_load((wf_dir / "ci.yml").read_text(encoding="utf-8"))
    ci_on = ci_parsed.get("on") or ci_parsed.get(True)
    assert "push" in ci_on and "pull_request" in ci_on

    daily_parsed = yaml.safe_load((wf_dir / "daily_ingest.yml").read_text(encoding="utf-8"))
    daily_on = daily_parsed.get("on") or daily_parsed.get(True)
    assert "schedule" in daily_on and "workflow_dispatch" in daily_on

    weekly_parsed = yaml.safe_load((wf_dir / "weekly_drift_ct.yml").read_text(encoding="utf-8"))
    weekly_on = weekly_parsed.get("on") or weekly_parsed.get(True)
    assert "schedule" in weekly_on and "workflow_dispatch" in weekly_on
    assert "force_retrain" in weekly_on["workflow_dispatch"]["inputs"]
