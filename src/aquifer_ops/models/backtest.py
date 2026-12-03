"""4-fold chronological rolling-origin backtest, metrics, and MLflow @champion gate."""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import tempfile
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import polars as pl
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

from aquifer_ops.features.panel_builder import DEFAULT_PANEL_PATH, HORIZONS
from aquifer_ops.models.lgbm_delta import LightGBMDeltaForecaster
from aquifer_ops.models.lstm_torch import LSTMDeltaForecaster
from aquifer_ops.models.naive import SeasonalNaiveForecaster

logger = logging.getLogger(__name__)

DEFAULT_REPORT_PATH = Path("reports/phase2_backtest.json")
DEFAULT_PREDICTIONS_PATH = Path("data/curated/backtest_predictions.parquet")
DEFAULT_MLFLOW_URI = "sqlite:///mlflow.db"

MIN_RMSE_IMPROVEMENT_PCT = 5.0
MIN_NSE_THRESHOLD = 0.70


@dataclass(frozen=True)
class BacktestFold:
    """Chronological rolling-origin fold definition."""

    fold_id: str
    regime: str
    cutoff_date: date
    eval_days: int = 60


DEFAULT_FOLDS: tuple[BacktestFold, ...] = (
    BacktestFold("fold_1_pre_monsoon", "Pre-Monsoon Peak", date(2025, 3, 15), 60),
    BacktestFold("fold_2_sw_monsoon", "SW Monsoon Onset", date(2025, 6, 15), 60),
    BacktestFold("fold_3_ne_monsoon", "NE Monsoon Recharge", date(2025, 10, 1), 60),
    BacktestFold("fold_4_post_monsoon", "Post-Monsoon Recession", date(2026, 1, 15), 60),
)


class _PickledForecasterPyfunc(mlflow.pyfunc.PythonModel):
    """Lightweight MLflow pyfunc wrapper around a single-horizon pickled forecaster."""

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        with Path(context.artifacts["forecaster_pkl"]).open("rb") as fh:
            self._bundle = pickle.load(fh)

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> np.ndarray:
        forecaster = self._bundle["forecaster"]
        horizon = int(self._bundle["horizon"])
        pl_df = pl.from_pandas(model_input)
        return forecaster.predict(pl_df)[horizon]


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int | None]:
    """Compute RMSE, MAE, and Nash-Sutcliffe Efficiency (NSE)."""
    if len(y_true) == 0:
        return {"n_obs": 0, "rmse": None, "mae": None, "nse": None}
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    nse = float(1.0 - np.sum(err ** 2) / denom) if denom > 1e-12 else None
    return {
        "n_obs": len(y_true),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "nse": round(nse, 4) if nse is not None else None,
    }


def _purge_training_targets(panel: pl.DataFrame, cutoff_date: date) -> pl.DataFrame:
    """Filter panel to <= cutoff_date and nullify any delta_depth_h whose target > cutoff_date."""
    base = panel.filter(pl.col("date") <= cutoff_date)
    exprs = [
        pl.when(pl.col("date") <= cutoff_date - timedelta(days=h))
        .then(pl.col(f"delta_depth_{h}"))
        .otherwise(None)
        .alias(f"delta_depth_{h}")
        for h in HORIZONS
    ]
    return base.with_columns(exprs)


def _evaluate_predictions(preds_df: pl.DataFrame) -> dict[str, Any]:
    """Compute cohort metrics (Bengaluru Urban, Bengaluru, Karnataka) per model & horizon."""
    cohorts = {
        "bengaluru_urban": pl.col("is_bengaluru_urban") == 1,
        "bengaluru": pl.col("is_bengaluru") == 1,
        "karnataka": pl.lit(True),
    }
    summary: dict[str, Any] = {}
    for model_name in sorted(preds_df["model"].unique().to_list()):
        summary[model_name] = {}
        for cohort_name, cohort_expr in cohorts.items():
            summary[model_name][cohort_name] = {}
            for h in HORIZONS:
                sub = preds_df.filter(
                    (pl.col("model") == model_name) & (pl.col("horizon") == h) & cohort_expr
                )
                y_true = sub["y_true_depth_m"].to_numpy()
                y_pred = sub["y_pred_depth_m"].to_numpy()
                summary[model_name][cohort_name][f"h{h}"] = compute_regression_metrics(y_true, y_pred)
    return summary


def _compute_per_station_urban_breakdown(preds_df: pl.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Compute per-station Bengaluru Urban RMSE/MAE/NSE for each candidate model."""
    urban = preds_df.filter(pl.col("is_bengaluru_urban") == 1)
    breakdown: dict[str, list[dict[str, Any]]] = {}
    for model_name in sorted(urban["model"].unique().to_list()):
        rows: list[dict[str, Any]] = []
        m_df = urban.filter(pl.col("model") == model_name)
        for (sid, block), grp in m_df.group_by(["station_id", "block"], maintain_order=True):
            overall = compute_regression_metrics(
                grp["y_true_depth_m"].to_numpy(), grp["y_pred_depth_m"].to_numpy()
            )
            per_h: dict[str, Any] = {}
            for h in HORIZONS:
                sub_h = grp.filter(pl.col("horizon") == h)
                per_h[f"h{h}"] = compute_regression_metrics(
                    sub_h["y_true_depth_m"].to_numpy(), sub_h["y_pred_depth_m"].to_numpy()
                )
            rows.append(
                {
                    "station_id": str(sid),
                    "block": str(block),
                    "overall": overall,
                    "by_horizon": per_h,
                }
            )
        rows.sort(
            key=lambda r: (
                -(r["overall"]["rmse"] if r["overall"]["rmse"] is not None else -1.0),
                r["station_id"],
            )
        )
        breakdown[model_name] = rows
    return breakdown


def _configure_mlflow() -> str:
    """Load .env if present and configure MLflow tracking URI safely."""
    load_dotenv()
    env_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if env_uri and "your_dagshub_username" not in env_uri:
        tracking_uri = env_uri
    else:
        tracking_uri = DEFAULT_MLFLOW_URI
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("aquifer-ops-blr-phase2")
    return tracking_uri


def evaluate_promotion_gates(
    cohort_metrics: dict[str, Any],
    candidates: tuple[str, ...] = ("lgbm_delta", "lstm_torch"),
) -> dict[str, dict[str, Any]]:
    """Evaluate MLflow @champion promotion gate per horizon on Bengaluru cohort."""
    gates: dict[str, dict[str, Any]] = {}
    naive_blr = cohort_metrics["seasonal_naive"]["bengaluru"]

    for h in HORIZONS:
        h_key = f"h{h}"
        naive_rmse = naive_blr[h_key]["rmse"]
        naive_nse = naive_blr[h_key]["nse"]

        candidate_evals: list[dict[str, Any]] = []
        eligible: list[dict[str, Any]] = []

        for cand in candidates:
            cand_m = cohort_metrics[cand]["bengaluru"][h_key]
            c_rmse = cand_m["rmse"]
            c_nse = cand_m["nse"]
            if naive_rmse is None or c_rmse is None or c_nse is None or naive_rmse <= 0:
                reason = "Insufficient observations to compute RMSE/NSE"
                imp_pct = None
                passed = False
            else:
                imp_pct = round(((naive_rmse - c_rmse) / naive_rmse) * 100.0, 2)
                reasons: list[str] = []
                if imp_pct < MIN_RMSE_IMPROVEMENT_PCT:
                    reasons.append(
                        f"Bengaluru RMSE improvement {imp_pct:.2f}% < {MIN_RMSE_IMPROVEMENT_PCT:.1f}%"
                    )
                if c_nse <= MIN_NSE_THRESHOLD:
                    reasons.append(f"Bengaluru NSE {c_nse:.4f} <= {MIN_NSE_THRESHOLD:.2f}")
                passed = len(reasons) == 0
                reason = "Passed all promotion gates" if passed else "; ".join(reasons)

            entry = {
                "model": cand,
                "bengaluru_rmse": c_rmse,
                "bengaluru_nse": c_nse,
                "naive_bengaluru_rmse": naive_rmse,
                "naive_bengaluru_nse": naive_nse,
                "rmse_improvement_pct": imp_pct,
                "passed": passed,
                "reason": reason,
            }
            candidate_evals.append(entry)
            if passed:
                eligible.append(entry)

        champion: dict[str, Any] | None = None
        if eligible:
            champion = min(eligible, key=lambda e: float(e["bengaluru_rmse"]))

        gates[h_key] = {
            "horizon": h,
            "promoted": champion is not None,
            "champion_model": champion["model"] if champion else None,
            "registered_model_name": f"aquifer-blr-h{h}",
            "alias": "champion" if champion else None,
            "candidates": candidate_evals,
        }

    return gates


def _log_and_register_models(
    panel: pl.DataFrame,
    preds_df: pl.DataFrame,
    cohort_metrics: dict[str, Any],
    fold_metrics: list[dict[str, Any]],
    gates: dict[str, dict[str, Any]],
    tracking_uri: str,
) -> dict[str, Any]:
    """Log all 3 models to MLflow and register @champion models that pass the gate."""
    run_ids: dict[str, str] = {}
    registry_actions: dict[str, Any] = {}

    # Fit final full-panel models (up to dataset max date) for artifact logging/registration
    max_date = panel["date"].max()
    assert max_date is not None
    full_train = _purge_training_targets(panel, max_date)

    final_models: dict[str, Any] = {
        "seasonal_naive": SeasonalNaiveForecaster().fit(full_train),
        "lgbm_delta": LightGBMDeltaForecaster().fit(full_train),
        "lstm_torch": LSTMDeltaForecaster().fit(full_train, cutoff_date=max_date),
    }

    client = MlflowClient(tracking_uri=tracking_uri)

    for model_name, forecaster in final_models.items():
        with mlflow.start_run(run_name=model_name) as run:
            run_ids[model_name] = run.info.run_id
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("horizons", list(HORIZONS))
            mlflow.log_param("n_folds", len(DEFAULT_FOLDS))
            mlflow.log_param("max_train_date", str(max_date))

            for cohort_name, horizon_dict in cohort_metrics[model_name].items():
                for h_key, m in horizon_dict.items():
                    for stat_key in ("rmse", "mae", "nse"):
                        val = m.get(stat_key)
                        if val is not None:
                            mlflow.log_metric(f"{cohort_name}_{h_key}_{stat_key}", float(val))

            for fm in fold_metrics:
                if fm["model"] != model_name:
                    continue
                for h_key, m in fm["bengaluru"].items():
                    if m.get("rmse") is not None:
                        mlflow.log_metric(f"{fm['fold_id']}_blr_{h_key}_rmse", float(m["rmse"]))

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                for h in HORIZONS:
                    pkl_path = tmp / f"{model_name}_h{h}.pkl"
                    with pkl_path.open("wb") as fh:
                        pickle.dump({"forecaster": forecaster, "horizon": h}, fh)
                    mlflow.pyfunc.log_model(
                        name=f"model_h{h}",
                        python_model=_PickledForecasterPyfunc(),
                        artifacts={"forecaster_pkl": str(pkl_path)},
                    )

    # Apply promotion gate in MLflow Model Registry (only when gate passes)
    for h_key, gate_info in gates.items():
        champ_model = gate_info["champion_model"]
        reg_name = gate_info["registered_model_name"]
        if champ_model is None:
            registry_actions[h_key] = {
                "registered_model_name": reg_name,
                "promoted": False,
                "reason": "; ".join(
                    f"{c['model']}: {c['reason']}" for c in gate_info["candidates"]
                ),
            }
            continue

        champ_run_id = run_ids[champ_model]
        model_uri = f"runs:/{champ_run_id}/model_{h_key}"
        mv = mlflow.register_model(model_uri=model_uri, name=reg_name)
        client.set_registered_model_alias(
            name=reg_name,
            alias="champion",
            version=mv.version,
        )
        registry_actions[h_key] = {
            "registered_model_name": reg_name,
            "promoted": True,
            "champion_model": champ_model,
            "version": mv.version,
            "alias": "champion",
            "run_id": champ_run_id,
        }

    return {"tracking_uri": tracking_uri, "run_ids": run_ids, "registry": registry_actions}


def run_backtest(
    panel_path: Path = DEFAULT_PANEL_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    folds: tuple[BacktestFold, ...] = DEFAULT_FOLDS,
) -> dict[str, Any]:
    """Execute 4-fold chronological rolling-origin backtest across all 3 models."""
    panel = pl.read_parquet(panel_path).with_columns(pl.col("date").cast(pl.Date))

    prediction_frames: list[pl.DataFrame] = []
    fold_metrics: list[dict[str, Any]] = []

    for fold in folds:
        logger.info(
            "Running %s (%s): cutoff=%s, eval_days=%d",
            fold.fold_id,
            fold.regime,
            fold.cutoff_date,
            fold.eval_days,
        )
        train_panel = _purge_training_targets(panel, fold.cutoff_date)
        eval_end = fold.cutoff_date + timedelta(days=fold.eval_days)
        eval_base = panel.filter(
            (pl.col("date") > fold.cutoff_date)
            & (pl.col("date") <= eval_end)
            & pl.col("depth_bgl_m").is_not_null()
        ).sort(["station_id", "date"])

        if eval_base.is_empty():
            logger.warning("Fold %s has empty evaluation window; skipping.", fold.fold_id)
            continue

        naive_model = SeasonalNaiveForecaster().fit(train_panel)
        lgbm_model = LightGBMDeltaForecaster().fit(train_panel)
        lstm_model = LSTMDeltaForecaster().fit(train_panel, cutoff_date=fold.cutoff_date)

        # Pass causal history up to eval_end; predict() never uses rows > origin date
        history_up_to_eval = panel.filter(pl.col("date") <= eval_end)

        model_preds: dict[str, dict[int, np.ndarray]] = {
            "seasonal_naive": naive_model.predict(eval_base),
            "lgbm_delta": lgbm_model.predict(eval_base),
            "lstm_torch": lstm_model.predict(eval_base, history_panel=history_up_to_eval),
        }

        for model_name, h_map in model_preds.items():
            fold_blr_summary: dict[str, Any] = {}
            for h in HORIZONS:
                target_col = f"target_depth_{h}"
                delta_col = f"delta_depth_{h}"
                valid_mask = eval_base[target_col].is_not_null().to_numpy()
                if not np.any(valid_mask):
                    continue
                sub = eval_base.filter(pl.col(target_col).is_not_null())
                y_pred_all = h_map[h][valid_mask]
                origin = sub["depth_bgl_m"].to_numpy()
                y_true = sub[target_col].to_numpy()
                y_true_delta = sub[delta_col].to_numpy()
                y_pred_delta = y_pred_all - origin

                target_dates = [d + timedelta(days=h) for d in sub["date"].to_list()]
                pred_frame = pl.DataFrame(
                    {
                        "fold_id": [fold.fold_id] * sub.height,
                        "regime": [fold.regime] * sub.height,
                        "model": [model_name] * sub.height,
                        "horizon": [h] * sub.height,
                        "station_id": sub["station_id"].to_list(),
                        "district": sub["district"].to_list(),
                        "block": sub["block"].to_list(),
                        "is_bengaluru_urban": sub["is_bengaluru_urban"].to_list(),
                        "is_bengaluru": sub["is_bengaluru"].to_list(),
                        "origin_date": sub["date"].to_list(),
                        "target_date": target_dates,
                        "origin_depth_m": origin,
                        "y_true_depth_m": y_true,
                        "y_pred_depth_m": y_pred_all,
                        "y_true_delta_m": y_true_delta,
                        "y_pred_delta_m": y_pred_delta,
                        "residual_m": y_pred_all - y_true,
                    }
                )
                prediction_frames.append(pred_frame)

                blr_mask = (sub["is_bengaluru"] == 1).to_numpy()
                fold_blr_summary[f"h{h}"] = compute_regression_metrics(
                    y_true[blr_mask], y_pred_all[blr_mask]
                )

            fold_metrics.append(
                {
                    "fold_id": fold.fold_id,
                    "regime": fold.regime,
                    "cutoff_date": fold.cutoff_date.isoformat(),
                    "model": model_name,
                    "bengaluru": fold_blr_summary,
                }
            )

    preds_df = pl.concat(prediction_frames, how="vertical")
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    preds_df.write_parquet(predictions_path)
    logger.info("Wrote %d backtest predictions -> %s", preds_df.height, predictions_path)

    cohort_metrics = _evaluate_predictions(preds_df)
    urban_stations = _compute_per_station_urban_breakdown(preds_df)
    gates = evaluate_promotion_gates(cohort_metrics)

    tracking_uri = _configure_mlflow()
    mlflow_info = _log_and_register_models(
        panel=panel,
        preds_df=preds_df,
        cohort_metrics=cohort_metrics,
        fold_metrics=fold_metrics,
        gates=gates,
        tracking_uri=tracking_uri,
    )

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "folds": [
            {
                "fold_id": f.fold_id,
                "regime": f.regime,
                "cutoff_date": f.cutoff_date.isoformat(),
                "eval_days": f.eval_days,
            }
            for f in folds
        ],
        "cohort_metrics": cohort_metrics,
        "fold_metrics": fold_metrics,
        "bengaluru_urban_stations": urban_stations,
        "promotion_gates": gates,
        "mlflow": mlflow_info,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved Phase 2 backtest report -> %s", report_path)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 2 4-fold backtest and MLflow gate.")
    parser.add_argument("--panel-path", type=Path, default=DEFAULT_PANEL_PATH)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--predictions-path", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    report = run_backtest(
        panel_path=args.panel_path,
        report_path=args.report_path,
        predictions_path=args.predictions_path,
    )
    print(json.dumps({"promotion_gates": report["promotion_gates"], "mlflow": report["mlflow"]}, indent=2))


if __name__ == "__main__":
    main()
