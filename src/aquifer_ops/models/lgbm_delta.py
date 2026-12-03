"""Global LightGBM forecaster trained on first differences (delta_depth_h)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from aquifer_ops.features.panel_builder import HORIZONS

LGBM_FEATURE_COLS: list[str] = [
    "depth_input",
    "depth_anomaly_fold",
    "days_since_obs",
    "depth_lag_1",
    "depth_lag_3",
    "depth_lag_7",
    "depth_lag_14",
    "depth_lag_30",
    "drawdown_vel_7",
    "drawdown_vel_30",
    "daily_range_input",
    "daily_range_roll7",
    "precipitation_sum",
    "et0_fao_evapotranspiration",
    "temperature_2m_mean",
    "soil_moisture_28_to_100cm_mean",
    "precip_sum_7",
    "precip_sum_14",
    "precip_sum_30",
    "precip_sum_60",
    "precip_sum_90",
    "et0_sum_7",
    "et0_sum_14",
    "et0_sum_30",
    "et0_sum_60",
    "et0_sum_90",
    "water_deficit_7",
    "water_deficit_14",
    "water_deficit_30",
    "water_deficit_60",
    "water_deficit_90",
    "temp_mean_14",
    "soil_moisture_14",
    "sin_doy",
    "cos_doy",
    "lat",
    "lon",
    "rl_msl",
    "is_bengaluru_urban",
    "is_bengaluru",
    "station_idx",
]


@dataclass
class LightGBMDeltaForecaster:
    """Global LightGBM-Delta forecaster with one model per forecast horizon."""

    horizons: tuple[int, ...] = HORIZONS
    params: dict[str, Any] = field(
        default_factory=lambda: {
            "objective": "regression",
            "n_estimators": 800,
            "learning_rate": 0.04,
            "num_leaves": 63,
            "min_child_samples": 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
    )
    name: str = "lgbm_delta"

    def __post_init__(self) -> None:
        self.models: dict[int, lgb.LGBMRegressor] = {}
        self.station_medians_: dict[str, float] = {}
        self.global_median_: float = 0.0

    def _add_fold_anomaly(self, df: pl.DataFrame) -> pd.DataFrame:
        """Compute training-fold-only depth anomaly and convert to pandas for LightGBM."""
        med_df = pl.DataFrame(
            {
                "station_id": list(self.station_medians_.keys()),
                "_st_med": list(self.station_medians_.values()),
            },
            schema={"station_id": pl.String, "_st_med": pl.Float64},
        )
        enriched = (
            df.join(med_df, on="station_id", how="left")
            .with_columns(
                (
                    pl.col("depth_input")
                    - pl.col("_st_med").fill_null(self.global_median_)
                ).alias("depth_anomaly_fold")
            )
            .drop("_st_med")
        )
        pdf = enriched.select(LGBM_FEATURE_COLS).to_pandas()
        pdf["station_idx"] = pdf["station_idx"].astype("category")
        return pdf

    def fit(self, train_df: pl.DataFrame) -> LightGBMDeltaForecaster:
        """Fit one LightGBM regressor per horizon with purged inner early-stopping split."""
        self.models = {}
        obs_train = train_df.filter(pl.col("depth_bgl_m").is_not_null())
        if obs_train.is_empty():
            raise ValueError("Training frame contains no observed depth_bgl_m rows.")

        self.global_median_ = float(obs_train["depth_bgl_m"].median())
        st_meds = obs_train.group_by("station_id").agg(
            pl.col("depth_bgl_m").median().alias("med")
        )
        self.station_medians_ = {
            str(r["station_id"]): float(r["med"]) for r in st_meds.iter_rows(named=True)
        }

        for h in self.horizons:
            target_col = f"delta_depth_{h}"
            sub = train_df.filter(
                pl.col(target_col).is_not_null() & pl.col("depth_bgl_m").is_not_null()
            ).sort(["date", "station_id"])
            if sub.is_empty():
                continue

            unique_dates = sub["date"].unique().sort()
            split_idx = max(1, int(len(unique_dates) * 0.85))
            inner_cutoff = unique_dates[min(split_idx, len(unique_dates) - 1)]
            inner_train_max = inner_cutoff - timedelta(days=h)

            tr_sub = sub.filter(pl.col("date") <= inner_train_max)
            va_sub = sub.filter(pl.col("date") > inner_cutoff)

            model = lgb.LGBMRegressor(**self.params)
            if tr_sub.height >= 200 and va_sub.height >= 50:
                x_tr = self._add_fold_anomaly(tr_sub)
                y_tr = tr_sub[target_col].to_numpy()
                x_va = self._add_fold_anomaly(va_sub)
                y_va = va_sub[target_col].to_numpy()
                model.fit(
                    x_tr,
                    y_tr,
                    eval_X=x_va,
                    eval_y=y_va,
                    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
                )
            else:
                x_all = self._add_fold_anomaly(sub)
                y_all = sub[target_col].to_numpy()
                model.fit(x_all, y_all)

            self.models[h] = model

        return self

    def predict(self, eval_df: pl.DataFrame) -> dict[int, np.ndarray]:
        """Predict depth_bgl_m at t+h via origin_depth + predicted delta."""
        if eval_df.is_empty():
            return {h: np.empty(0, dtype=np.float64) for h in self.horizons}

        x_eval = self._add_fold_anomaly(eval_df)
        origin = eval_df["depth_bgl_m"].to_numpy()
        preds: dict[int, np.ndarray] = {}
        for h in self.horizons:
            model = self.models.get(h)
            if model is None:
                preds[h] = np.clip(origin.copy(), 0.0, 350.0)
            else:
                pred_delta = model.predict(x_eval)
                preds[h] = np.clip(origin + pred_delta, 0.0, 350.0)
        return preds
