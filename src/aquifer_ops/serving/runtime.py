"""Zero-Torch, zero-Polars serving runtime for Plumbline FastAPI inference."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

HORIZONS: tuple[int, ...] = (7, 14, 30)
WEATHER_WINDOWS: tuple[int, ...] = (7, 14, 30, 60, 90)

LSTM_SEQ_FEATURES: tuple[str, ...] = (
    "depth_input",
    "daily_range_input",
    "precipitation_sum",
    "et0_fao_evapotranspiration",
    "soil_moisture_28_to_100cm_mean",
    "sin_doy",
    "cos_doy",
)

LGBM_FEATURE_COLS: tuple[str, ...] = (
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
)


def _sigmoid_f32(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid matching PyTorch float32 semantics."""
    x64 = x.astype(np.float64)
    pos = x64 >= 0.0
    out = np.empty_like(x64)
    out[pos] = 1.0 / (1.0 + np.exp(-x64[pos]))
    exp_neg = np.exp(x64[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out.astype(np.float32)


def _gelu_f32(x: np.ndarray) -> np.ndarray:
    """Exact Gaussian Error Linear Unit matching torch.nn.GELU(approximate='none')."""
    x64 = x.astype(np.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    flat = x64.ravel()
    erf_vals = np.fromiter(
        (math.erf(v * inv_sqrt2) for v in flat),
        dtype=np.float64,
        count=flat.size,
    ).reshape(x64.shape)
    return (0.5 * x64 * (1.0 + erf_vals)).astype(np.float32)


class NumpyLSTMForecaster:
    """Pure-NumPy multi-horizon LSTM forecaster loaded from .npz + .json artifacts."""

    def __init__(self, weights: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
        self.weights = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.horizons: tuple[int, ...] = tuple(int(h) for h in meta["horizons"])
        self.seq_len: int = int(meta["seq_len"])
        self.emb_dim: int = int(meta["emb_dim"])
        self.hidden_size: int = int(meta["hidden_size"])
        self.num_layers: int = int(meta["num_layers"])
        self.feature_cols: list[str] = list(meta["feature_cols"])
        self.station_vocab: dict[str, int] = {
            str(k): int(v) for k, v in meta["station_vocab"].items()
        }
        self.mean: np.ndarray = self.weights["scaler_mean"]
        self.std: np.ndarray = self.weights["scaler_std"]
        self.station_emb: np.ndarray = self.weights["station_emb.weight"]

    @classmethod
    def load(cls, serving_dir: Path) -> NumpyLSTMForecaster:
        """Load pure-NumPy LSTM weights and metadata from ``serving_dir``."""
        weights_path = serving_dir / "lstm_champion.npz"
        meta_path = serving_dir / "lstm_meta.json"
        if not weights_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Missing NumPy LSTM serving artifacts in {serving_dir}. "
                "Run `uv run python -m aquifer_ops.serving.export_bundle` first."
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(weights_path) as npz:
            weights = {key: npz[key] for key in npz.files}
        return cls(weights=weights, meta=meta)

    def _forward_batch(self, x_seq: np.ndarray, station_ids: np.ndarray) -> np.ndarray:
        """Execute exact forward pass of _MultiHorizonLSTMNet in float32 NumPy."""
        cur_seq = np.asarray(x_seq, dtype=np.float32)
        batch_size, seq_len, _ = cur_seq.shape

        last_hidden = np.zeros((batch_size, self.hidden_size), dtype=np.float32)
        for layer_idx in range(self.num_layers):
            w_ih = self.weights[f"lstm.weight_ih_l{layer_idx}"]
            w_hh = self.weights[f"lstm.weight_hh_l{layer_idx}"]
            b_ih = self.weights[f"lstm.bias_ih_l{layer_idx}"]
            b_hh = self.weights[f"lstm.bias_hh_l{layer_idx}"]

            x_proj = cur_seq @ w_ih.T + (b_ih + b_hh)
            h = np.zeros((batch_size, self.hidden_size), dtype=np.float32)
            c = np.zeros((batch_size, self.hidden_size), dtype=np.float32)

            next_seq = (
                np.empty((batch_size, seq_len, self.hidden_size), dtype=np.float32)
                if layer_idx < self.num_layers - 1
                else None
            )

            for t in range(seq_len):
                gates = x_proj[:, t, :] + h @ w_hh.T
                i_g, f_g, g_g, o_g = np.split(gates, 4, axis=1)
                i_act = _sigmoid_f32(i_g)
                f_act = _sigmoid_f32(f_g)
                g_act = np.tanh(g_g)
                o_act = _sigmoid_f32(o_g)
                c = f_act * c + i_act * g_act
                h = o_act * np.tanh(c)
                if next_seq is not None:
                    next_seq[:, t, :] = h

            last_hidden = h
            if next_seq is not None:
                cur_seq = next_seq

        emb = self.station_emb[station_ids]
        concat = np.concatenate([last_hidden, emb], axis=-1)

        # nn.LayerNorm(eps=1e-5, elementwise_affine=True)
        mean = np.mean(concat, axis=-1, keepdims=True)
        var = np.var(concat, axis=-1, keepdims=True)
        normed = (concat - mean) / np.sqrt(var + np.float32(1e-5))
        normed = normed * self.weights["head.0.weight"] + self.weights["head.0.bias"]

        hidden = normed @ self.weights["head.2.weight"].T + self.weights["head.2.bias"]
        activated = _gelu_f32(hidden)
        deltas = activated @ self.weights["head.4.weight"].T + self.weights["head.4.bias"]
        return deltas.astype(np.float64)

    def predict_station(
        self,
        station_id: str,
        origin_date: date,
        current_depth: float,
        station_history: pd.DataFrame,
    ) -> dict[int, float]:
        """Predict 7/14/30d depth_bgl_m for a single station using trailing seq_len days."""
        hist = station_history
        if "station_id" in hist.columns:
            hist = hist[hist["station_id"] == station_id]
        hist = hist[hist["date"] <= origin_date].sort_values("date")

        if len(hist) < self.seq_len:
            return {h: float(np.clip(current_depth, 0.0, 350.0)) for h in self.horizons}

        window_df = hist.iloc[-self.seq_len :]
        feats = window_df[self.feature_cols].to_numpy(dtype=np.float32)
        feats_norm = (feats - self.mean) / self.std
        feats_norm = np.where(np.isnan(feats_norm), np.float32(0.0), feats_norm)

        st_code = np.array([self.station_vocab.get(station_id, 0)], dtype=np.int64)
        deltas = self._forward_batch(feats_norm[None, :, :], st_code)[0]

        return {
            h: float(np.clip(current_depth + deltas[idx], 0.0, 350.0))
            for idx, h in enumerate(self.horizons)
        }


class RuntimeLightGBMForecaster:
    """Zero-Scikit-Learn LightGBM-Delta forecaster backed by native Booster text files."""

    def __init__(
        self,
        boosters: dict[int, lgb.Booster],
        meta: dict[str, Any],
    ) -> None:
        self.boosters = boosters
        self.horizons: tuple[int, ...] = tuple(int(h) for h in meta["horizons"])
        self.feature_cols: list[str] = list(meta["feature_cols"])
        self.station_medians: dict[str, float] = {
            str(k): float(v) for k, v in meta["station_medians"].items()
        }
        self.global_median: float = float(meta["global_median"])

    @classmethod
    def load(cls, serving_dir: Path) -> RuntimeLightGBMForecaster:
        """Load LightGBM native boosters and fold median metadata."""
        meta_path = serving_dir / "lgbm_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Missing LightGBM serving metadata in {serving_dir}. "
                "Run `uv run python -m aquifer_ops.serving.export_bundle` first."
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        boosters: dict[int, lgb.Booster] = {}
        for h_raw in meta["horizons"]:
            h = int(h_raw)
            model_file = serving_dir / f"lgbm_h{h}.txt"
            if model_file.exists():
                boosters[h] = lgb.Booster(model_file=str(model_file))
        return cls(boosters=boosters, meta=meta)

    def predict_df(self, eval_df: pd.DataFrame) -> dict[int, np.ndarray]:
        """Predict depth_bgl_m at t+h via origin_depth + predicted delta."""
        if eval_df.empty:
            return {h: np.empty(0, dtype=np.float64) for h in self.horizons}

        work = eval_df.copy()
        st_meds = work["station_id"].astype(str).map(self.station_medians).fillna(self.global_median)
        work["depth_anomaly_fold"] = work["depth_input"].astype(float) - st_meds.astype(float)

        x_eval = work[self.feature_cols].copy()
        x_eval["station_idx"] = x_eval["station_idx"].astype("category")

        origin = work["depth_bgl_m"].to_numpy(dtype=np.float64)
        preds: dict[int, np.ndarray] = {}
        for h in self.horizons:
            booster = self.boosters.get(h)
            if booster is None:
                preds[h] = np.clip(origin.copy(), 0.0, 350.0)
            else:
                pred_delta = np.asarray(booster.predict(x_eval, num_threads=1), dtype=np.float64)
                preds[h] = np.clip(origin + pred_delta, 0.0, 350.0)
        return preds


class RuntimeSeasonalNaiveForecaster:
    """JSON-backed Seasonal-Naive + Persistence lookup forecaster."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.horizons: tuple[int, ...] = tuple(int(h) for h in payload["horizons"])
        self.station_doy_delta: dict[int, dict[tuple[str, int], float]] = {}
        self.district_doy_delta: dict[int, dict[tuple[str, int], float]] = {}
        self.global_doy_delta: dict[int, dict[int, float]] = {}

        for h in self.horizons:
            h_str = str(h)
            st_raw = payload["station_doy_delta"].get(h_str, {})
            self.station_doy_delta[h] = {
                (str(sid), int(doy)): float(val)
                for sid, doy_map in st_raw.items()
                for doy, val in doy_map.items()
            }
            dist_raw = payload["district_doy_delta"].get(h_str, {})
            self.district_doy_delta[h] = {
                (str(dist), int(doy)): float(val)
                for dist, doy_map in dist_raw.items()
                for doy, val in doy_map.items()
            }
            self.global_doy_delta[h] = {
                int(k): float(v)
                for k, v in payload["global_doy_delta"].get(h_str, {}).items()
            }

    @classmethod
    def load(cls, serving_dir: Path) -> RuntimeSeasonalNaiveForecaster:
        """Load JSON seasonal-naive delta lookup tables from ``serving_dir``."""
        path = serving_dir / "seasonal_naive.json"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing seasonal_naive.json in {serving_dir}. "
                "Run `uv run python -m aquifer_ops.serving.export_bundle` first."
            )
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def predict_station(
        self,
        station_id: str,
        district: str,
        doy: int,
        current_depth: float,
    ) -> dict[int, float]:
        """Predict 7/14/30d depth_bgl_m via station -> district -> global median delta."""
        preds: dict[int, float] = {}
        for h in self.horizons:
            val = self.station_doy_delta.get(h, {}).get((station_id, doy))
            if val is None:
                val = self.district_doy_delta.get(h, {}).get((district, doy))
            if val is None:
                val = self.global_doy_delta.get(h, {}).get(doy, 0.0)
            preds[h] = float(np.clip(current_depth + val, 0.0, 350.0))
        return preds


def apply_recent_shocks_pd(
    station_history: pd.DataFrame,
    rainfall_shock_pct: float,
    et0_shock_pct: float,
    pumping_shock_pct: float,
) -> pd.DataFrame:
    """Proportionally perturb the latest 60-day meteorological and pumping features in Pandas."""
    rain_mult = 1.0 + rainfall_shock_pct / 100.0
    et0_mult = 1.0 + et0_shock_pct / 100.0
    pump_mult = 1.0 + pumping_shock_pct / 100.0
    soil_mult = 1.0 + 0.15 * (rainfall_shock_pct / 100.0) - 0.15 * (et0_shock_pct / 100.0)

    df = station_history.copy()
    if df.empty:
        return df

    tail_start = max(0, len(df) - 60)
    idx = df.index[tail_start:]

    df.loc[idx, "precipitation_sum"] = (df.loc[idx, "precipitation_sum"] * rain_mult).clip(lower=0.0)
    df.loc[idx, "et0_fao_evapotranspiration"] = (
        df.loc[idx, "et0_fao_evapotranspiration"] * et0_mult
    ).clip(lower=0.0, upper=15.0)
    df.loc[idx, "soil_moisture_28_to_100cm_mean"] = (
        df.loc[idx, "soil_moisture_28_to_100cm_mean"] * soil_mult
    ).clip(lower=0.02, upper=0.65)
    df.loc[idx, "soil_moisture_14"] = (df.loc[idx, "soil_moisture_14"] * soil_mult).clip(
        lower=0.02, upper=0.65
    )
    df.loc[idx, "daily_range_input"] = (df.loc[idx, "daily_range_input"] * pump_mult).clip(lower=0.0)
    df.loc[idx, "daily_range_roll7"] = (df.loc[idx, "daily_range_roll7"] * pump_mult).clip(lower=0.0)

    for win in WEATHER_WINDOWS:
        p_col = f"precip_sum_{win}"
        e_col = f"et0_sum_{win}"
        d_col = f"water_deficit_{win}"
        orig_p = df.loc[idx, p_col]
        orig_e = df.loc[idx, e_col]
        df.loc[idx, p_col] = (orig_p * rain_mult).clip(lower=0.0)
        df.loc[idx, e_col] = (orig_e * et0_mult).clip(lower=0.0)
        df.loc[idx, d_col] = orig_p * rain_mult - orig_e * et0_mult

    return df
