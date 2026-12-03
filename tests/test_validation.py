"""Unit tests for Phase 1 Pandera schemas, quarantine rules, and sensor health."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import pandera.errors as pa_err
import polars as pl
import pytest
from fixtures.validation_fixtures import (
    FIXTURES_DIR,
    make_quarantine_ingest_rows,
    make_telemetry_6h_rows,
    make_weather_daily_df,
)

from aquifer_ops.validation import (
    ValidationPaths,
    load_bengaluru_stations,
    quarantine_6h_jumps,
    quarantine_daily_jumps,
    run_validation_pipeline,
    validate_telemetry_6h,
    validate_telemetry_daily,
    validate_weather_daily,
)


def _ingest_contract_split(csv_path: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Apply the ingestion sign-normalization & pre-inversion quarantine contract."""
    raw = pl.read_csv(csv_path).rename(
        {
            "Station": "station_id",
            "District": "district",
            "Block": "block",
            "Latitude": "lat",
            "Longitude": "lon",
            "RL_MSL": "rl_msl",
            "Data Acquisition Time": "timestamp",
            "Groundwater Level Telemetry 6 Hourly (meter)": "raw_depth_m",
        }
    ).with_columns(pl.col("timestamp").str.to_datetime("%Y-%m-%d %H:%M:%S"))

    quarantine_ingest = (
        raw.filter(pl.col("raw_depth_m") > 0.0)
        .with_columns(pl.lit("positive_raw_anomaly").alias("quarantine_reason"))
    )
    telemetry_6h = (
        raw.filter(pl.col("raw_depth_m") <= 0.0)
        .with_columns((-1.0 * pl.col("raw_depth_m")).alias("depth_bgl_m"))
    )
    return telemetry_6h, quarantine_ingest


def test_sign_inversion_and_positive_sentinel_quarantine_before_inversion() -> None:
    """Raw negative readings invert to positive depth_bgl_m; +1.00 m is quarantined first."""
    telemetry_6h, quarantine_ingest = _ingest_contract_split(
        FIXTURES_DIR / "nwdp_sample.csv"
    )

    adugodi_clean = telemetry_6h.filter(pl.col("station_id") == "Adugodi_1")
    assert adugodi_clean["depth_bgl_m"].to_list() == [12.5, 12.6]

    validated = validate_telemetry_6h(telemetry_6h)
    assert len(validated) == 3

    assert quarantine_ingest.height == 3
    assert set(quarantine_ingest["quarantine_reason"].to_list()) == {
        "positive_raw_anomaly"
    }
    assert 1.0 in quarantine_ingest["raw_depth_m"].to_list()
    # Confirm +1.00 m was quarantined BEFORE sign inversion and never leaked into telemetry_6h.
    assert 1.0 not in telemetry_6h["depth_bgl_m"].to_list()

    # Kannamangala_2 has 2/3 (66.7% > 25%) positive_raw_anomaly -> corrupted.
    # Adugodi_1 has 1/3 (33.3% > 25%) positive_raw_anomaly -> corrupted in this 3-row slice.
    weather = make_weather_daily_df([date(2026, 11, 25)])
    result = run_validation_pipeline(
        telemetry_6h_df=telemetry_6h,
        quarantine_ingest_df=quarantine_ingest,
        weather_daily_df=weather,
        bengaluru_stations={},
        persist=False,
    )
    statuses = dict(
        zip(
            result.sensor_health["station_id"].to_list(),
            result.sensor_health["status"].to_list(),
            strict=True,
        )
    )
    assert statuses["Kannamangala_2"] == "corrupted"


@pytest.mark.parametrize(
    ("overrides", "should_fail"),
    [
        ({}, False),
        ({"depth_bgl_m": -0.1}, True),
        ({"depth_bgl_m": 350.1}, True),
        ({"lat": 11.4}, True),
        ({"lat": 18.6}, True),
        ({"lon": 73.9}, True),
        ({"lon": 78.7}, True),
        ({"station_id": None}, True),
        ({"timestamp": None}, True),
    ],
)
def test_pandera_telemetry_6h_bounds(
    overrides: dict[str, object], should_fail: bool
) -> None:
    """TELEMETRY_6H_SCHEMA enforces depth_bgl_m [0, 350], Karnataka bbox, and non-null keys."""
    row: dict[str, object] = {
        "station_id": "Adugodi_1",
        "district": "Bangalore Urban",
        "block": "Bangalore South",
        "lat": 12.94,
        "lon": 77.70,
        "rl_msl": 890.0,
        "timestamp": datetime(2026, 11, 25, 0, 0),
        "raw_depth_m": -12.5,
        "depth_bgl_m": 12.5,
    }
    row.update(overrides)
    df = pd.DataFrame([row])

    if should_fail:
        with pytest.raises((pa_err.SchemaError, pa_err.SchemaErrors)):
            validate_telemetry_6h(df)
    else:
        validated = validate_telemetry_6h(df)
        assert len(validated) == 1


@pytest.mark.parametrize(
    ("overrides", "should_fail"),
    [
        ({}, False),
        ({"depth_bgl_m": -1.0}, True),
        ({"depth_bgl_m": 355.0}, True),
        ({"daily_range_m": -0.01}, True),
        ({"obs_count": 0}, True),
        ({"obs_count": 5}, True),
        ({"date": None}, True),
    ],
)
def test_pandera_telemetry_daily_bounds(
    overrides: dict[str, object], should_fail: bool
) -> None:
    """TELEMETRY_DAILY_SCHEMA enforces daily depth, range, and obs_count in 1..4."""
    row: dict[str, object] = {
        "station_id": "Adugodi_1",
        "district": "Bangalore Urban",
        "date": date(2026, 11, 25),
        "depth_bgl_m": 12.5,
        "daily_range_m": 0.4,
        "obs_count": 4,
    }
    row.update(overrides)
    df = pd.DataFrame([row])

    if should_fail:
        with pytest.raises((pa_err.SchemaError, pa_err.SchemaErrors)):
            validate_telemetry_daily(df)
    else:
        validated = validate_telemetry_daily(df)
        assert len(validated) == 1


@pytest.mark.parametrize(
    ("overrides", "should_fail"),
    [
        ({}, False),
        ({"precipitation_sum": -0.5}, True),
        ({"et0_fao_evapotranspiration": -0.1}, True),
        ({"et0_fao_evapotranspiration": 15.1}, True),
        ({"temperature_2m_mean": None}, True),
        ({"soil_moisture_28_to_100cm_mean": None}, True),
    ],
)
def test_pandera_weather_daily_bounds(
    overrides: dict[str, object], should_fail: bool
) -> None:
    """WEATHER_DAILY_SCHEMA enforces precip >= 0, ET0 in [0, 15], and non-null soil/temp."""
    row: dict[str, object] = {
        "grid_lat": 12.94,
        "grid_lon": 77.70,
        "date": date(2026, 11, 25),
        "precipitation_sum": 1.2,
        "et0_fao_evapotranspiration": 4.5,
        "temperature_2m_mean": 24.0,
        "soil_moisture_28_to_100cm_mean": 0.25,
        "source": "archive",
    }
    row.update(overrides)
    df = pd.DataFrame([row])

    if should_fail:
        with pytest.raises((pa_err.SchemaError, pa_err.SchemaErrors)):
            validate_weather_daily(df)
    else:
        validated = validate_weather_daily(df)
        assert len(validated) == 1


def test_72h_flatline_detection_stuck() -> None:
    """A station with >= 4 identical readings in its latest 72h window is marked 'stuck'."""
    t6h = pl.concat(
        [
            make_telemetry_6h_rows("Stuck_Stn", [14.25, 14.25, 14.25, 14.25]),
            make_telemetry_6h_rows("Healthy_Stn", [10.0, 10.1, 10.2, 10.15]),
        ]
    )
    result = run_validation_pipeline(
        telemetry_6h_df=t6h,
        quarantine_ingest_df=make_quarantine_ingest_rows("Stuck_Stn", []),
        weather_daily_df=make_weather_daily_df(),
        bengaluru_stations={},
        persist=False,
    )
    statuses = dict(
        zip(
            result.sensor_health["station_id"].to_list(),
            result.sensor_health["status"].to_list(),
            strict=True,
        )
    )
    assert statuses["Stuck_Stn"] == "stuck"
    assert statuses["Healthy_Stn"] == "ok"


def test_6h_and_daily_jump_quarantine(tmp_path: Path) -> None:
    """6h jumps > 5 m go to quarantine_jumps.parquet; daily jumps > 8 m go to quarantine_audit."""
    # Station A: 6h jump of 7.0 m (10.0 -> 17.0) at index 2.
    stn_6h = make_telemetry_6h_rows(
        "Jump6h_Stn",
        [10.0, 10.1, 17.0, 17.1],
        start_ts=datetime(2026, 11, 24, 0, 0),
    )
    clean_6h, q_6h = quarantine_6h_jumps(stn_6h)
    assert q_6h.height == 1
    assert q_6h["quarantine_reason"].to_list() == ["jump_6h_gt_5m"]
    assert q_6h["depth_bgl_m"].to_list() == [17.0]
    assert clean_6h.height == 3

    # Station B: gradual 6h steps across day boundary (10 -> 14 -> 18.5 -> 20.0)
    # stay <= 5m per 6h, but daily median jumps by > 8 m (12.0 -> 20.5).
    daily_df = pl.DataFrame(
        [
            {
                "station_id": "JumpDay_Stn",
                "district": "Bangalore Urban",
                "block": "Bangalore South",
                "lat": 12.94,
                "lon": 77.70,
                "rl_msl": 890.0,
                "date": date(2026, 11, 24),
                "depth_bgl_m": 12.0,
                "daily_range_m": 4.0,
                "obs_count": 2,
            },
            {
                "station_id": "JumpDay_Stn",
                "district": "Bangalore Urban",
                "block": "Bangalore South",
                "lat": 12.94,
                "lon": 77.70,
                "rl_msl": 890.0,
                "date": date(2026, 11, 25),
                "depth_bgl_m": 21.0,
                "daily_range_m": 1.0,
                "obs_count": 2,
            },
        ]
    )
    clean_daily, q_daily = quarantine_daily_jumps(daily_df)
    assert clean_daily.height == 1
    assert q_daily.height == 1
    assert q_daily["quarantine_reason"].to_list() == ["jump_daily_gt_8m"]

    # End-to-end persistence check: curated Parquet + DuckDB + JSON report.
    stn_daily_jump_6h = make_telemetry_6h_rows(
        "JumpDay_Stn",
        [10.0, 14.5, 19.0, 23.5],
        start_ts=datetime(2026, 11, 24, 18, 0),
    )
    combined_6h = pl.concat([stn_6h, stn_daily_jump_6h])
    paths = ValidationPaths(
        curated_dir=tmp_path / "curated",
        duckdb_path=tmp_path / "curated" / "aquifer.duckdb",
        report_path=tmp_path / "reports" / "phase1_sensor_health.json",
        bengaluru_config_path=FIXTURES_DIR / "stations_bengaluru_sample.yaml",
    )
    result = run_validation_pipeline(
        paths=paths,
        telemetry_6h_df=combined_6h,
        quarantine_ingest_df=make_quarantine_ingest_rows("Jump6h_Stn", [1.0]),
        weather_daily_df=make_weather_daily_df(),
        persist=True,
    )

    assert (tmp_path / "curated" / "quarantine_jumps.parquet").exists()
    q_jumps_disk = pl.read_parquet(tmp_path / "curated" / "quarantine_jumps.parquet")
    assert q_jumps_disk.height == 1
    assert set(result.quarantine_audit["quarantine_reason"].to_list()) == {
        "positive_raw_anomaly",
        "jump_6h_gt_5m",
        "jump_daily_gt_8m",
    }

    conn = duckdb.connect(str(paths.duckdb_path), read_only=True)
    try:
        tables = {
            row[0]
            for row in conn.execute("SHOW TABLES").fetchall()
        }
        assert tables == {
            "telemetry_daily",
            "quarantine_audit",
            "sensor_health",
            "weather_daily",
        }
        audit_count = conn.execute("SELECT COUNT(*) FROM quarantine_audit").fetchone()[0]
        assert audit_count == result.quarantine_audit.height
    finally:
        conn.close()

    report_disk = json.loads(paths.report_path.read_text(encoding="utf-8"))
    assert report_disk["curated_row_counts"]["quarantine_jumps_6h"] == 1


def test_72h_staleness_detection() -> None:
    """Stations with latest valid timestamp < dataset_max_ts - 72h are marked 'stale'."""
    latest = datetime(2026, 11, 26, 0, 0)
    stale_ts = latest - timedelta(hours=78)
    boundary_ts = latest - timedelta(hours=72)

    t6h = pl.concat(
        [
            make_telemetry_6h_rows("Fresh_Stn", [10.0, 10.2], start_ts=latest - timedelta(hours=6)),
            make_telemetry_6h_rows("Boundary_Stn", [11.0, 11.2], start_ts=boundary_ts - timedelta(hours=6)),
            make_telemetry_6h_rows("Stale_Stn", [12.0, 12.2], start_ts=stale_ts - timedelta(hours=6)),
        ]
    )
    q_empty = make_quarantine_ingest_rows("Fresh_Stn", []).head(0)

    result = run_validation_pipeline(
        telemetry_6h_df=t6h,
        quarantine_ingest_df=q_empty,
        weather_daily_df=make_weather_daily_df(),
        bengaluru_stations={},
        persist=False,
    )
    statuses = dict(
        zip(
            result.sensor_health["station_id"].to_list(),
            result.sensor_health["status"].to_list(),
            strict=True,
        )
    )
    assert statuses["Fresh_Stn"] == "ok"
    assert statuses["Boundary_Stn"] == "ok"
    assert statuses["Stale_Stn"] == "stale"


def test_bengaluru_urban_circuit_breaker() -> None:
    """retrain_halted is True iff >30% of active Bengaluru Urban stations are unhealthy."""
    latest = datetime(2026, 11, 26, 0, 0)
    stale_start = latest - timedelta(hours=120)
    ok_start = latest - timedelta(hours=18)

    # 10 Bengaluru Urban stations + 1 Bengaluru Rural unhealthy station (must not affect Urban ratio).
    urban_ok_ids = [f"Urban_OK_{i}" for i in range(7)]
    urban_stale_ids = [f"Urban_Bad_{i}" for i in range(3)]

    # Case 1: exactly 3/10 (30.0%) Urban unhealthy + 1 Rural stale -> False (not > 30%).
    frames_30pct = [
        make_telemetry_6h_rows(sid, [10.0, 10.1, 10.2, 10.3], start_ts=ok_start)
        for sid in urban_ok_ids
    ] + [
        make_telemetry_6h_rows(sid, [10.0, 10.1], start_ts=stale_start)
        for sid in urban_stale_ids
    ] + [
        make_telemetry_6h_rows(
            "Rural_Stale",
            [8.0, 8.1],
            start_ts=stale_start,
            district="Bangalore Rural",
            block="Devanahalli",
        )
    ]
    q_empty = make_quarantine_ingest_rows("Urban_OK_0", []).head(0)
    res_30 = run_validation_pipeline(
        telemetry_6h_df=pl.concat(frames_30pct),
        quarantine_ingest_df=q_empty,
        weather_daily_df=make_weather_daily_df(),
        bengaluru_stations={},
        persist=False,
    )
    assert res_30.retrain_halted is False
    assert res_30.report["bengaluru_urban_outage_pct"] == 30.0

    # Case 2: flip 1 more Urban station to 'stuck' -> 4/10 (40.0% > 30%) -> True.
    frames_40pct = [
        make_telemetry_6h_rows(sid, [10.0, 10.1, 10.2, 10.3], start_ts=ok_start)
        for sid in urban_ok_ids[:-1]
    ] + [
        make_telemetry_6h_rows(urban_ok_ids[-1], [15.5, 15.5, 15.5, 15.5], start_ts=ok_start)
    ] + [
        make_telemetry_6h_rows(sid, [10.0, 10.1], start_ts=stale_start)
        for sid in urban_stale_ids
    ]
    res_40 = run_validation_pipeline(
        telemetry_6h_df=pl.concat(frames_40pct),
        quarantine_ingest_df=q_empty,
        weather_daily_df=make_weather_daily_df(),
        bengaluru_stations={},
        persist=False,
    )
    assert res_40.retrain_halted is True
    assert res_40.report["bengaluru_urban_outage_pct"] == 40.0


def test_load_bengaluru_stations_yaml() -> None:
    """load_bengaluru_stations parses YAML configs and returns {} when missing."""
    loaded = load_bengaluru_stations(FIXTURES_DIR / "stations_bengaluru_sample.yaml")
    assert len(loaded) == 5
    assert loaded["Adugodi_1"]["district"] == "Bangalore Urban"
    assert loaded["Devanhalli_1"]["assessment_block"] == "Devanahalli"
    assert load_bengaluru_stations(FIXTURES_DIR / "does_not_exist.yaml") == {}
