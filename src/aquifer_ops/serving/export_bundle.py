"""Export lightweight serving artifacts (compact Parquet slices + trained models)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
from datetime import timedelta
from pathlib import Path
from typing import Any

import mlflow
import polars as pl
from dotenv import load_dotenv

from aquifer_ops.models.lgbm_delta import LightGBMDeltaForecaster
from aquifer_ops.models.lstm_torch import LSTMDeltaForecaster
from aquifer_ops.models.naive import SeasonalNaiveForecaster

logger = logging.getLogger(__name__)

DEFAULT_PANEL_PATH = Path("data/curated/panel_features.parquet")
DEFAULT_BACKTEST_PREDS_PATH = Path("data/curated/backtest_predictions.parquet")
DEFAULT_BACKTEST_REPORT_PATH = Path("reports/phase2_backtest.json")
DEFAULT_SERVING_DIR = Path("artifacts/serving")
DEFAULT_MLFLOW_URI = "sqlite:///mlflow.db"


def _load_model_from_mlflow(model_uri: str, tracking_uri: str) -> Any | None:
    try:
        mlflow.set_tracking_uri(tracking_uri)
        pyfunc_model = mlflow.pyfunc.load_model(model_uri)
        wrapped = pyfunc_model.unwrap_python_model()
        bundle = getattr(wrapped, "_bundle", None)
        if bundle is not None and "forecaster" in bundle:
            return bundle["forecaster"]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load %s from MLflow (%s).", model_uri, exc)
    return None


def export_serving_bundle(
    *,
    panel_path: Path = DEFAULT_PANEL_PATH,
    backtest_preds_path: Path = DEFAULT_BACKTEST_PREDS_PATH,
    backtest_report_path: Path = DEFAULT_BACKTEST_REPORT_PATH,
    serving_dir: Path = DEFAULT_SERVING_DIR,
    recent_days: int = 300,
) -> dict[str, Any]:
    """Export compact Bengaluru Parquet slices and serialized models for container serving."""
    serving_dir.mkdir(parents=True, exist_ok=True)

    panel = pl.read_parquet(panel_path).with_columns(pl.col("date").cast(pl.Date))
    blr_panel = panel.filter(pl.col("is_bengaluru") == 1).sort(["station_id", "date"])
    max_d = blr_panel["date"].max()
    assert max_d is not None
    cutoff = max_d - timedelta(days=recent_days)
    recent_panel = blr_panel.filter(pl.col("date") >= cutoff)
    panel_out = serving_dir / "bengaluru_panel_recent.parquet"
    recent_panel.write_parquet(panel_out)

    preds_out = serving_dir / "bengaluru_backtest_recent.parquet"
    preds_count = 0
    if backtest_preds_path.exists():
        bp = pl.read_parquet(backtest_preds_path).filter(pl.col("is_bengaluru") == 1)
        bp.write_parquet(preds_out)
        preds_count = bp.height

    load_dotenv()
    env_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    tracking_uri = (
        env_uri if env_uri and "your_dagshub_username" not in env_uri else DEFAULT_MLFLOW_URI
    )

    lstm_model = _load_model_from_mlflow("models:/aquifer-blr-h30@champion", tracking_uri)
    lgbm_model = None
    naive_model = None
    if backtest_report_path.exists():
        rep = json.loads(backtest_report_path.read_text(encoding="utf-8"))
        run_ids = rep.get("mlflow", {}).get("run_ids", {})
        if "lgbm_delta" in run_ids:
            lgbm_model = _load_model_from_mlflow(
                f"runs:/{run_ids['lgbm_delta']}/model_h30", tracking_uri
            )
        if "seasonal_naive" in run_ids:
            naive_model = _load_model_from_mlflow(
                f"runs:/{run_ids['seasonal_naive']}/model_h7", tracking_uri
            )

    if naive_model is None:
        naive_model = SeasonalNaiveForecaster().fit(panel)
    if lgbm_model is None:
        lgbm_model = LightGBMDeltaForecaster().fit(panel)
    if lstm_model is None:
        lstm_model = LSTMDeltaForecaster().fit(panel, cutoff_date=max_d)

    models_out = serving_dir / "models.pkl"
    with models_out.open("wb") as fh:
        pickle.dump(
            {
                "seasonal_naive": naive_model,
                "lgbm_delta": lgbm_model,
                "lstm_torch": lstm_model,
            },
            fh,
        )

    return {
        "panel_rows": recent_panel.height,
        "backtest_rows": preds_count,
        "models_path": str(models_out),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Export compact serving bundle.")
    parser.add_argument("--serving-dir", type=Path, default=DEFAULT_SERVING_DIR)
    args = parser.parse_args()
    res = export_serving_bundle(serving_dir=args.serving_dir)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
