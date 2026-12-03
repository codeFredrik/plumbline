"""Seasonal-Naive + Persistence Hybrid baseline forecaster."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from aquifer_ops.features.panel_builder import HORIZONS


@dataclass
class SeasonalNaiveForecaster:
    """Predicts delta_depth_h using training-fold median delta in a +-15 day DOY window."""

    horizons: tuple[int, ...] = HORIZONS
    doy_window: int = 15
    min_station_obs: int = 3
    min_district_obs: int = 5
    name: str = "seasonal_naive"

    def __post_init__(self) -> None:
        self._station_doy_delta: dict[int, dict[tuple[str, int], float]] = {}
        self._district_doy_delta: dict[int, dict[tuple[str, int], float]] = {}
        self._global_doy_delta: dict[int, dict[int, float]] = {}

    @staticmethod
    def _doy_in_window(target_doy: int, candidate_doys: np.ndarray, window: int) -> np.ndarray:
        diff = np.abs(candidate_doys - target_doy)
        circ_diff = np.minimum(diff, 365 - diff)
        return circ_diff <= window

    def fit(self, train_df: pl.DataFrame) -> SeasonalNaiveForecaster:
        """Fit per-horizon DOY-window delta lookup tables strictly on training data."""
        self._station_doy_delta = {}
        self._district_doy_delta = {}
        self._global_doy_delta = {}

        if train_df.is_empty():
            return self

        df = train_df.with_columns(pl.col("date").dt.ordinal_day().alias("_doy"))
        all_doys = np.arange(1, 367, dtype=np.int32)

        for h in self.horizons:
            target_col = f"delta_depth_{h}"
            sub = df.filter(pl.col(target_col).is_not_null()).select(
                ["station_id", "district", "_doy", target_col]
            )
            if sub.is_empty():
                self._station_doy_delta[h] = {}
                self._district_doy_delta[h] = {}
                self._global_doy_delta[h] = {}
                continue

            doys = sub["_doy"].to_numpy()
            vals = sub[target_col].to_numpy()

            global_map: dict[int, float] = {}
            for d in all_doys:
                mask = self._doy_in_window(int(d), doys, self.doy_window)
                global_map[int(d)] = float(np.median(vals[mask])) if np.any(mask) else 0.0
            self._global_doy_delta[h] = global_map

            dist_map: dict[tuple[str, int], float] = {}
            for (dist,), grp in sub.group_by(["district"], maintain_order=False):
                d_doys = grp["_doy"].to_numpy()
                d_vals = grp[target_col].to_numpy()
                for d in all_doys:
                    mask = self._doy_in_window(int(d), d_doys, self.doy_window)
                    if int(np.sum(mask)) >= self.min_district_obs:
                        dist_map[(str(dist), int(d))] = float(np.median(d_vals[mask]))
            self._district_doy_delta[h] = dist_map

            st_map: dict[tuple[str, int], float] = {}
            for (sid,), grp in sub.group_by(["station_id"], maintain_order=False):
                s_doys = grp["_doy"].to_numpy()
                s_vals = grp[target_col].to_numpy()
                for d in all_doys:
                    mask = self._doy_in_window(int(d), s_doys, self.doy_window)
                    if int(np.sum(mask)) >= self.min_station_obs:
                        st_map[(str(sid), int(d))] = float(np.median(s_vals[mask]))
            self._station_doy_delta[h] = st_map

        return self

    def predict(self, eval_df: pl.DataFrame) -> dict[int, np.ndarray]:
        """Predict depth_bgl_m at t+h via origin_depth + predicted seasonal delta."""
        if eval_df.is_empty():
            return {h: np.empty(0, dtype=np.float64) for h in self.horizons}

        stations = eval_df["station_id"].to_list()
        districts = eval_df["district"].to_list()
        doys = eval_df["date"].dt.ordinal_day().to_list()
        origin = eval_df["depth_bgl_m"].to_numpy()

        preds: dict[int, np.ndarray] = {}
        for h in self.horizons:
            st_map = self._station_doy_delta.get(h, {})
            dist_map = self._district_doy_delta.get(h, {})
            gl_map = self._global_doy_delta.get(h, {})

            deltas = np.empty(len(stations), dtype=np.float64)
            for i, (sid, dist, doy) in enumerate(zip(stations, districts, doys, strict=True)):
                d_int = int(doy)
                val = st_map.get((str(sid), d_int))
                if val is None:
                    val = dist_map.get((str(dist), d_int))
                if val is None:
                    val = gl_map.get(d_int, 0.0)
                deltas[i] = val

            preds[h] = np.clip(origin + deltas, 0.0, 350.0)

        return preds
