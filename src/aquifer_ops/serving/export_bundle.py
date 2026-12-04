"""Export lightweight serving artifacts (compact Parquet slices + zero-Torch model weights)."""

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
import numpy as np
import polars as pl
from dotenv import load_dotenv

from aquifer_ops.models.lgbm_delta import LGBM_FEATURE_COLS, LightGBMDeltaForecaster
from aquifer_ops.models.lstm_torch import LSTM_SEQ_FEATURES, LSTMDeltaForecaster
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


def export_lightweight_models(
    *,
    lstm_model: LSTMDeltaForecaster,
    lgbm_model: LightGBMDeltaForecaster,
    naive_model: SeasonalNaiveForecaster,
    serving_dir: Path,
    bengaluru_station_ids: set[str] | None = None,
    bengaluru_districts: set[str] | None = None,
) -> dict[str, str]:
    """Export pure-NumPy LSTM weights, LightGBM Booster .txt files, and Seasonal-Naive JSON."""
    serving_dir.mkdir(parents=True, exist_ok=True)
    if lstm_model.net_ is None or lstm_model.mean_ is None or lstm_model.std_ is None:
        raise RuntimeError("LSTMDeltaForecaster must be fit before exporting weights.")

    # 1. Pure-NumPy LSTM weights + metadata
    state_dict = lstm_model.net_.state_dict()
    arrays: dict[str, np.ndarray] = {
        key: tensor.detach().cpu().numpy().astype(np.float32)
        for key, tensor in state_dict.items()
    }
    arrays["scaler_mean"] = np.asarray(lstm_model.mean_, dtype=np.float32)
    arrays["scaler_std"] = np.asarray(lstm_model.std_, dtype=np.float32)

    lstm_npz = serving_dir / "lstm_champion.npz"
    np.savez_compressed(lstm_npz, **arrays)

    lstm_meta = {
        "horizons": [int(h) for h in lstm_model.horizons],
        "seq_len": int(lstm_model.seq_len),
        "emb_dim": int(lstm_model.emb_dim),
        "hidden_size": int(lstm_model.hidden_size),
        "num_layers": int(lstm_model.num_layers),
        "feature_cols": list(LSTM_SEQ_FEATURES),
        "station_vocab": {str(k): int(v) for k, v in lstm_model.station_vocab_.items()},
    }
    lstm_meta_path = serving_dir / "lstm_meta.json"
    lstm_meta_path.write_text(json.dumps(lstm_meta, indent=2), encoding="utf-8")

    # 2. Native LightGBM Boosters (.txt) + fold medians metadata (zero scikit-learn)
    lgbm_files: dict[str, str] = {}
    for h, reg in lgbm_model.models.items():
        booster_path = serving_dir / f"lgbm_h{int(h)}.txt"
        reg.booster_.save_model(str(booster_path))
        lgbm_files[str(h)] = str(booster_path)

    lgbm_meta = {
        "horizons": [int(h) for h in lgbm_model.horizons],
        "feature_cols": list(LGBM_FEATURE_COLS),
        "global_median": float(lgbm_model.global_median_),
        "station_medians": {str(k): float(v) for k, v in lgbm_model.station_medians_.items()},
    }
    lgbm_meta_path = serving_dir / "lgbm_meta.json"
    lgbm_meta_path.write_text(json.dumps(lgbm_meta, indent=2), encoding="utf-8")

    # 3. Compact Seasonal-Naive lookup JSON (scoped to Bengaluru stations/districts + global fallback)
    station_doy_nested: dict[str, dict[str, dict[str, float]]] = {}
    for h, mapping in naive_model._station_doy_delta.items():
        by_st: dict[str, dict[str, float]] = {}
        for (sid, doy), val in mapping.items():
            sid_str = str(sid)
            if bengaluru_station_ids is not None and sid_str not in bengaluru_station_ids:
                continue
            by_st.setdefault(sid_str, {})[str(int(doy))] = round(float(val), 6)
        station_doy_nested[str(h)] = by_st

    district_doy_nested: dict[str, dict[str, dict[str, float]]] = {}
    for h, mapping in naive_model._district_doy_delta.items():
        by_dist: dict[str, dict[str, float]] = {}
        for (dist, doy), val in mapping.items():
            dist_str = str(dist)
            if bengaluru_districts is not None and dist_str not in bengaluru_districts:
                continue
            by_dist.setdefault(dist_str, {})[str(int(doy))] = round(float(val), 6)
        district_doy_nested[str(h)] = by_dist

    naive_payload = {
        "horizons": [int(h) for h in naive_model.horizons],
        "station_doy_delta": station_doy_nested,
        "district_doy_delta": district_doy_nested,
        "global_doy_delta": {
            str(h): {str(int(doy)): round(float(val), 6) for doy, val in mapping.items()}
            for h, mapping in naive_model._global_doy_delta.items()
        },
    }
    naive_path = serving_dir / "seasonal_naive.json"
    naive_path.write_text(json.dumps(naive_payload, separators=(",", ":")), encoding="utf-8")

    return {
        "lstm_weights": str(lstm_npz),
        "lstm_meta": str(lstm_meta_path),
        "lgbm_meta": str(lgbm_meta_path),
        "seasonal_naive": str(naive_path),
    }


def export_serving_bundle(
    *,
    panel_path: Path = DEFAULT_PANEL_PATH,
    backtest_preds_path: Path = DEFAULT_BACKTEST_PREDS_PATH,
    backtest_report_path: Path = DEFAULT_BACKTEST_REPORT_PATH,
    serving_dir: Path = DEFAULT_SERVING_DIR,
    recent_days: int = 300,
) -> dict[str, Any]:
    """Export compact Bengaluru Parquet slices and lightweight serving model artifacts."""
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

    blr_station_ids = {str(s) for s in blr_panel["station_id"].unique().to_list()}
    blr_districts = {str(d) for d in blr_panel["district"].unique().to_list()}
    lightweight_paths = export_lightweight_models(
        lstm_model=lstm_model,
        lgbm_model=lgbm_model,
        naive_model=naive_model,
        serving_dir=serving_dir,
        bengaluru_station_ids=blr_station_ids,
        bengaluru_districts=blr_districts,
    )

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
        "lightweight": lightweight_paths,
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
