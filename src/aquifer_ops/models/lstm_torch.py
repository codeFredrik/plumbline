"""Global multi-horizon PyTorch LSTM challenger predicting [delta_7, delta_14, delta_30]."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from aquifer_ops.features.panel_builder import HORIZONS

logger = logging.getLogger(__name__)

LSTM_SEQ_FEATURES: list[str] = [
    "depth_input",
    "daily_range_input",
    "precipitation_sum",
    "et0_fao_evapotranspiration",
    "soil_moisture_28_to_100cm_mean",
    "sin_doy",
    "cos_doy",
]


class _MultiHorizonLSTMNet(nn.Module):
    """Sequence-to-multi-horizon LSTM with station embedding."""

    def __init__(
        self,
        num_features: int,
        num_stations: int,
        emb_dim: int = 16,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_horizons: int = 3,
    ) -> None:
        super().__init__()
        self.station_emb = nn.Embedding(num_stations + 1, emb_dim)
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size + emb_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_size + emb_dim, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, num_horizons),
        )

    def forward(self, x_seq: torch.Tensor, station_ids: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x_seq)
        last_hidden = h_n[-1]
        emb = self.station_emb(station_ids)
        return self.head(torch.cat([last_hidden, emb], dim=-1))


@dataclass
class LSTMDeltaForecaster:
    """Global PyTorch LSTM predicting [delta_7, delta_14, delta_30] jointly."""

    horizons: tuple[int, ...] = HORIZONS
    seq_len: int = 60
    emb_dim: int = 16
    hidden_size: int = 48
    num_layers: int = 1
    dropout: float = 0.15
    batch_size: int = 2048
    max_epochs: int = 10
    lr: float = 3e-3
    weight_decay: float = 1e-4
    patience: int = 3
    seed: int = 42
    name: str = "lstm_torch"

    def __post_init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net_: _MultiHorizonLSTMNet | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.station_vocab_: dict[str, int] = {}

    def _fit_scaler(self, train_panel: pl.DataFrame) -> None:
        """Fit mean/std strictly on training-fold rows."""
        mat = train_panel.select(LSTM_SEQ_FEATURES).to_numpy().astype(np.float64)
        mean = np.nanmean(mat, axis=0)
        std = np.nanstd(mat, axis=0)
        mean = np.where(np.isnan(mean), 0.0, mean)
        std = np.where(np.isnan(std) | (std < 1e-6), 1.0, std)
        self.mean_ = mean.astype(np.float32)
        self.std_ = std.astype(np.float32)

        stations = sorted(train_panel["station_id"].unique().to_list())
        # Index 0 reserved for unknown/unseen station fallback
        self.station_vocab_ = {sid: idx + 1 for idx, sid in enumerate(stations)}

    def _build_windows_for_split(
        self,
        full_panel: pl.DataFrame,
        target_dates_df: pl.DataFrame,
        *,
        cutoff_date: date | None = None,
        require_targets: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build (X_seq, station_ids, y_targets, y_mask, key_dates) cleanly without leakage.

        Only sequence history strictly <= each row's origin date is ever accessed,
        and if ``cutoff_date`` is provided, targets where ``date + h > cutoff_date`` are masked out.
        """
        assert self.mean_ is not None and self.std_ is not None

        wanted_keys = set(
            zip(
                target_dates_df["station_id"].to_list(),
                target_dates_df["date"].to_list(),
                strict=True,
            )
        )
        relevant_stations = sorted({sid for sid, _ in wanted_keys})
        sub_panel = full_panel.filter(pl.col("station_id").is_in(relevant_stations)).sort(
            ["station_id", "date"]
        )

        target_cols = [f"delta_depth_{h}" for h in self.horizons]
        x_list: list[np.ndarray] = []
        s_list: list[np.ndarray] = []
        y_list: list[np.ndarray] = []
        m_list: list[np.ndarray] = []
        order_idx_list: list[np.ndarray] = []

        key_to_row_idx = {
            (sid, d): idx
            for idx, (sid, d) in enumerate(
                zip(
                    target_dates_df["station_id"].to_list(),
                    target_dates_df["date"].to_list(),
                    strict=True,
                )
            )
        }

        for (sid,), grp in sub_panel.group_by(["station_id"], maintain_order=True):
            sid_str = str(sid)
            dates = grp["date"].to_list()
            n_days = len(dates)
            if n_days < self.seq_len:
                continue

            feats = grp.select(LSTM_SEQ_FEATURES).to_numpy().astype(np.float32)
            feats_norm = (feats - self.mean_) / self.std_
            feats_norm = np.where(np.isnan(feats_norm), 0.0, feats_norm)

            windows = sliding_window_view(feats_norm, window_shape=self.seq_len, axis=0)
            # sliding_window_view over axis=0 puts window axis at the end: (N_win, F, seq_len)
            windows = np.swapaxes(windows, 1, 2)
            win_dates = dates[self.seq_len - 1 :]

            selected_pos: list[int] = []
            selected_row_ids: list[int] = []
            for pos, d in enumerate(win_dates):
                r_idx = key_to_row_idx.get((sid_str, d))
                if r_idx is not None:
                    selected_pos.append(pos)
                    selected_row_ids.append(r_idx)

            if not selected_pos:
                continue

            pos_arr = np.asarray(selected_pos, dtype=np.int64)
            x_sel = windows[pos_arr]
            st_code = self.station_vocab_.get(sid_str, 0)
            s_sel = np.full(len(pos_arr), st_code, dtype=np.int64)

            if require_targets:
                y_raw = grp.select(target_cols).to_numpy().astype(np.float32)[
                    self.seq_len - 1 :
                ][pos_arr]
                mask = ~np.isnan(y_raw)
                if cutoff_date is not None:
                    sel_dates = [win_dates[p] for p in selected_pos]
                    for h_idx, h in enumerate(self.horizons):
                        allowed = np.asarray(
                            [d + timedelta(days=h) <= cutoff_date for d in sel_dates],
                            dtype=bool,
                        )
                        mask[:, h_idx] &= allowed
                y_clean = np.where(mask, y_raw, 0.0)
                valid_any = np.any(mask, axis=1)
                if not np.any(valid_any):
                    continue
                x_list.append(x_sel[valid_any])
                s_list.append(s_sel[valid_any])
                y_list.append(y_clean[valid_any])
                m_list.append(mask[valid_any].astype(np.float32))
                order_idx_list.append(np.asarray(selected_row_ids, dtype=np.int64)[valid_any])
            else:
                x_list.append(x_sel)
                s_list.append(s_sel)
                y_list.append(np.zeros((len(pos_arr), len(self.horizons)), dtype=np.float32))
                m_list.append(np.ones((len(pos_arr), len(self.horizons)), dtype=np.float32))
                order_idx_list.append(np.asarray(selected_row_ids, dtype=np.int64))

        if not x_list:
            empty_x = np.empty((0, self.seq_len, len(LSTM_SEQ_FEATURES)), dtype=np.float32)
            empty_s = np.empty(0, dtype=np.int64)
            empty_y = np.empty((0, len(self.horizons)), dtype=np.float32)
            empty_m = np.empty((0, len(self.horizons)), dtype=np.float32)
            empty_idx = np.empty(0, dtype=np.int64)
            return empty_x, empty_s, empty_y, empty_m, empty_idx

        return (
            np.concatenate(x_list, axis=0),
            np.concatenate(s_list, axis=0),
            np.concatenate(y_list, axis=0),
            np.concatenate(m_list, axis=0),
            np.concatenate(order_idx_list, axis=0),
        )

    def fit(
        self,
        train_panel: pl.DataFrame,
        cutoff_date: date | None = None,
    ) -> LSTMDeltaForecaster:
        """Fit scaler, station embeddings, and LSTM on training fold with chronological early stop."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        effective_cutoff = cutoff_date or train_panel["date"].max()
        if effective_cutoff is None:
            raise ValueError("train_panel has no dates.")

        # Fit scaler strictly on rows available before the inner validation period
        unique_dates = train_panel["date"].unique().sort()
        split_idx = max(1, int(len(unique_dates) * 0.85))
        inner_cutoff = unique_dates[min(split_idx, len(unique_dates) - 1)]

        self._fit_scaler(train_panel.filter(pl.col("date") <= inner_cutoff))

        obs_rows = train_panel.filter(pl.col("depth_bgl_m").is_not_null())
        tr_targets = obs_rows.filter(pl.col("date") <= inner_cutoff - timedelta(days=min(self.horizons)))
        va_targets = obs_rows.filter(pl.col("date") > inner_cutoff)

        x_tr, s_tr, y_tr, m_tr, _ = self._build_windows_for_split(
            train_panel, tr_targets, cutoff_date=inner_cutoff, require_targets=True
        )
        x_va, s_va, y_va, m_va, _ = self._build_windows_for_split(
            train_panel, va_targets, cutoff_date=effective_cutoff, require_targets=True
        )

        if len(x_tr) == 0:
            raise ValueError("No valid 60-day training sequences available for LSTM.")

        net = _MultiHorizonLSTMNet(
            num_features=len(LSTM_SEQ_FEATURES),
            num_stations=len(self.station_vocab_),
            emb_dim=self.emb_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            num_horizons=len(self.horizons),
        ).to(self.device)

        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        criterion = nn.SmoothL1Loss(reduction="none", beta=1.0)

        train_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(x_tr),
                torch.from_numpy(s_tr),
                torch.from_numpy(y_tr),
                torch.from_numpy(m_tr),
            ),
            batch_size=self.batch_size,
            shuffle=True,
        )

        best_val = float("inf")
        best_state: dict[str, Any] | None = None
        stale_epochs = 0

        for epoch in range(self.max_epochs):
            net.train()
            train_loss_sum = 0.0
            train_batches = 0
            for bx, bs, by, bm in train_loader:
                bx = bx.to(self.device)
                bs = bs.to(self.device)
                by = by.to(self.device)
                bm = bm.to(self.device)
                optimizer.zero_grad()
                pred = net(bx, bs)
                loss = (criterion(pred, by) * bm).sum() / bm.sum().clamp_min(1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss_sum += float(loss.item())
                train_batches += 1

            if len(x_va) > 0:
                net.eval()
                with torch.no_grad():
                    vx = torch.from_numpy(x_va).to(self.device)
                    vs = torch.from_numpy(s_va).to(self.device)
                    vy = torch.from_numpy(y_va).to(self.device)
                    vm = torch.from_numpy(m_va).to(self.device)
                    v_pred = net(vx, vs)
                    val_loss = float(((criterion(v_pred, vy) * vm).sum() / vm.sum().clamp_min(1.0)).item())
                logger.info(
                    "LSTM epoch %d/%d train_loss=%.4f val_loss=%.4f",
                    epoch + 1,
                    self.max_epochs,
                    train_loss_sum / max(1, train_batches),
                    val_loss,
                )
                if val_loss < best_val - 1e-4:
                    best_val = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= self.patience:
                        break

        if best_state is not None:
            net.load_state_dict(best_state)
        self.net_ = net
        return self

    def predict(
        self,
        eval_df: pl.DataFrame,
        history_panel: pl.DataFrame | None = None,
    ) -> dict[int, np.ndarray]:
        """Predict depth_bgl_m at t+h using strictly causal <= t sequences."""
        if eval_df.is_empty():
            return {h: np.empty(0, dtype=np.float64) for h in self.horizons}
        if self.net_ is None:
            raise RuntimeError("LSTMDeltaForecaster must be fit before calling predict.")

        max_eval_date = eval_df["date"].max()
        context_panel = (
            history_panel.filter(pl.col("date") <= max_eval_date)
            if history_panel is not None and max_eval_date is not None
            else eval_df
        )

        x_ev, s_ev, _, _, row_ids = self._build_windows_for_split(
            context_panel, eval_df, require_targets=False
        )

        origin = eval_df["depth_bgl_m"].to_numpy()
        pred_deltas = np.zeros((eval_df.height, len(self.horizons)), dtype=np.float64)

        if len(x_ev) > 0:
            self.net_.eval()
            ev_loader = DataLoader(
                TensorDataset(torch.from_numpy(x_ev), torch.from_numpy(s_ev)),
                batch_size=self.batch_size * 2,
                shuffle=False,
            )
            chunks: list[np.ndarray] = []
            with torch.no_grad():
                for bx, bs in ev_loader:
                    out = self.net_(bx.to(self.device), bs.to(self.device))
                    chunks.append(out.cpu().numpy())
            all_out = np.concatenate(chunks, axis=0)
            pred_deltas[row_ids] = all_out

        return {
            h: np.clip(origin + pred_deltas[:, idx], 0.0, 350.0)
            for idx, h in enumerate(self.horizons)
        }
