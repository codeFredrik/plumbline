"""Unit tests proving zero look-ahead leakage in feature engineering and CV splits."""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl

from aquifer_ops.features.panel_builder import (
    build_panel_features,
    chronological_purged_split,
)


def _make_leakage_fixture() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Create a minimal deterministic 120-day fixture for causal leakage verification."""
    start = date(2025, 1, 1)
    days = [start + timedelta(days=i) for i in range(120)]
    tel_rows = []
    weather_rows = []
    for i, d in enumerate(days):
        tel_rows.append(
            {
                "station_id": "TestStation_1",
                "district": "Bangalore Urban",
                "block": "Bangalore City",
                "lat": 12.94,
                "lon": 77.70,
                "rl_msl": 876.0,
                "date": d,
                "depth_bgl_m": 10.0 + 0.05 * i,
                "daily_range_m": 0.2 + 0.01 * (i % 5),
                "obs_count": 4,
            }
        )
        weather_rows.append(
            {
                "grid_lat": 13.0,
                "grid_lon": 77.75,
                "date": d,
                "precipitation_sum": float((i % 7) * 2.5),
                "et0_fao_evapotranspiration": 4.0 + 0.1 * (i % 3),
                "temperature_2m_mean": 24.0 + 0.05 * (i % 10),
                "soil_moisture_28_to_100cm_mean": 0.28 + 0.001 * (i % 4),
                "source": "archive",
            }
        )

    sensor_health = pl.DataFrame({"station_id": ["TestStation_1"], "status": ["ok"]})
    return pl.DataFrame(tel_rows), sensor_health, pl.DataFrame(weather_rows)


def test_future_mutation_causes_zero_change_at_t() -> None:
    """Mutating depth_bgl_m and precipitation_sum after date t must not change features at <= t."""
    tel_orig, health, weather_orig = _make_leakage_fixture()
    cutoff_t = date(2025, 4, 10)  # day 99 -> full 90-day weather + 30-day depth lags exist

    panel_orig = build_panel_features(
        telemetry_daily=tel_orig,
        sensor_health=health,
        weather_daily=weather_orig,
        station_config_path=None,
        output_path=None,
    )

    # Mutate all telemetry and weather strictly AFTER cutoff_t
    tel_mut = tel_orig.with_columns(
        pl.when(pl.col("date") > cutoff_t)
        .then(pl.col("depth_bgl_m") + 99.0)
        .otherwise(pl.col("depth_bgl_m"))
        .alias("depth_bgl_m")
    )
    weather_mut = weather_orig.with_columns(
        pl.when(pl.col("date") > cutoff_t)
        .then(pl.col("precipitation_sum") + 500.0)
        .otherwise(pl.col("precipitation_sum"))
        .alias("precipitation_sum")
    )

    panel_mut = build_panel_features(
        telemetry_daily=tel_mut,
        sensor_health=health,
        weather_daily=weather_mut,
        station_config_path=None,
        output_path=None,
    )

    feature_cols = [
        c
        for c in panel_orig.columns
        if not c.startswith("target_depth_") and not c.startswith("delta_depth_")
    ]

    orig_le_t = panel_orig.filter(pl.col("date") <= cutoff_t).select(feature_cols)
    mut_le_t = panel_mut.filter(pl.col("date") <= cutoff_t).select(feature_cols)
    assert orig_le_t.equals(mut_le_t)


def test_chronological_purged_split_has_zero_horizon_overlap() -> None:
    """Purged split must drop all training rows where origin_date + horizon > cutoff_date."""
    tel, health, weather = _make_leakage_fixture()
    panel = build_panel_features(
        telemetry_daily=tel,
        sensor_health=health,
        weather_daily=weather,
        station_config_path=None,
        output_path=None,
    )
    cutoff = date(2025, 3, 15)
    for horizon in (7, 14, 30):
        train_df, eval_df = chronological_purged_split(
            panel, cutoff_date=cutoff, horizon=horizon, eval_days=30
        )
        assert train_df.height > 0
        assert eval_df.height > 0
        max_train_date = train_df["date"].max()
        min_eval_date = eval_df["date"].min()
        assert max_train_date is not None and min_eval_date is not None
        assert max_train_date + timedelta(days=horizon) <= cutoff
        assert min_eval_date > cutoff


def test_corrupted_stations_excluded_and_targets_not_forward_filled() -> None:
    """Corrupted stations are dropped and missing target days stay null (no ffill on targets)."""
    tel, _, weather = _make_leakage_fixture()
    # Drop one observation day inside the series and add a corrupted station
    tel_gap = tel.filter(pl.col("date") != date(2025, 3, 20))
    tel_corrupt = tel.with_columns(pl.lit("CorruptStation_1").alias("station_id"))
    combined_tel = pl.concat([tel_gap, tel_corrupt], how="vertical")
    health = pl.DataFrame(
        {
            "station_id": ["TestStation_1", "CorruptStation_1"],
            "status": ["ok", "corrupted"],
        }
    )

    panel = build_panel_features(
        telemetry_daily=combined_tel,
        sensor_health=health,
        weather_daily=weather,
        station_config_path=None,
        output_path=None,
    )
    assert "CorruptStation_1" not in panel["station_id"].unique().to_list()
    gap_row = panel.filter(pl.col("date") == date(2025, 3, 20))
    assert gap_row["depth_bgl_m"][0] is None
    assert gap_row["days_since_obs"][0] == 1
    assert gap_row["depth_input"][0] is not None  # <= 3 day input lag ffill allowed
    assert gap_row["delta_depth_7"][0] is None  # target delta must remain null
