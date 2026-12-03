"""Strict Pandera DataFrameSchema definitions for AquiferOps-BLR."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
import polars as pl

KARNATAKA_LAT_MIN = 11.5
KARNATAKA_LAT_MAX = 18.5
KARNATAKA_LON_MIN = 74.0
KARNATAKA_LON_MAX = 78.6

DEPTH_BGL_MIN_M = 0.0
DEPTH_BGL_MAX_M = 350.0

ET0_MIN_MM = 0.0
ET0_MAX_MM = 15.0


def _to_pandas(df: pd.DataFrame | pl.DataFrame) -> pd.DataFrame:
    """Convert a Polars or Pandas DataFrame into a Pandas DataFrame for validation."""
    if isinstance(df, pl.DataFrame):
        return df.to_pandas()
    if isinstance(df, pd.DataFrame):
        return df
    raise TypeError(f"Expected pandas.DataFrame or polars.DataFrame, got {type(df)!r}")


TELEMETRY_6H_SCHEMA = pa.DataFrameSchema(
    columns={
        "station_id": pa.Column(
            str,
            nullable=False,
            checks=[pa.Check.str_length(min_value=1)],
            coerce=True,
        ),
        "district": pa.Column(
            str,
            nullable=False,
            checks=[pa.Check.str_length(min_value=1)],
            coerce=True,
        ),
        "block": pa.Column(str, nullable=True, required=False, coerce=True),
        "lat": pa.Column(
            float,
            nullable=False,
            checks=[
                pa.Check.ge(KARNATAKA_LAT_MIN),
                pa.Check.le(KARNATAKA_LAT_MAX),
            ],
            coerce=True,
        ),
        "lon": pa.Column(
            float,
            nullable=False,
            checks=[
                pa.Check.ge(KARNATAKA_LON_MIN),
                pa.Check.le(KARNATAKA_LON_MAX),
            ],
            coerce=True,
        ),
        "rl_msl": pa.Column(float, nullable=True, required=False, coerce=True),
        "timestamp": pa.Column(pa.DateTime, nullable=False, coerce=True),
        "raw_depth_m": pa.Column(float, nullable=False, required=False, coerce=True),
        "depth_bgl_m": pa.Column(
            float,
            nullable=False,
            checks=[
                pa.Check.ge(DEPTH_BGL_MIN_M),
                pa.Check.le(DEPTH_BGL_MAX_M),
            ],
            coerce=True,
        ),
    },
    strict=True,
    coerce=True,
)


TELEMETRY_DAILY_SCHEMA = pa.DataFrameSchema(
    columns={
        "station_id": pa.Column(
            str,
            nullable=False,
            checks=[pa.Check.str_length(min_value=1)],
            coerce=True,
        ),
        "district": pa.Column(
            str,
            nullable=False,
            checks=[pa.Check.str_length(min_value=1)],
            coerce=True,
        ),
        "block": pa.Column(str, nullable=True, required=False, coerce=True),
        "lat": pa.Column(
            float,
            nullable=False,
            required=False,
            checks=[
                pa.Check.ge(KARNATAKA_LAT_MIN),
                pa.Check.le(KARNATAKA_LAT_MAX),
            ],
            coerce=True,
        ),
        "lon": pa.Column(
            float,
            nullable=False,
            required=False,
            checks=[
                pa.Check.ge(KARNATAKA_LON_MIN),
                pa.Check.le(KARNATAKA_LON_MAX),
            ],
            coerce=True,
        ),
        "rl_msl": pa.Column(float, nullable=True, required=False, coerce=True),
        "date": pa.Column(pa.DateTime, nullable=False, coerce=True),
        "depth_bgl_m": pa.Column(
            float,
            nullable=False,
            checks=[
                pa.Check.ge(DEPTH_BGL_MIN_M),
                pa.Check.le(DEPTH_BGL_MAX_M),
            ],
            coerce=True,
        ),
        "daily_range_m": pa.Column(
            float,
            nullable=False,
            checks=[pa.Check.ge(0.0)],
            coerce=True,
        ),
        "obs_count": pa.Column(
            int,
            nullable=False,
            checks=[pa.Check.ge(1), pa.Check.le(4)],
            coerce=True,
        ),
    },
    strict=True,
    coerce=True,
)


WEATHER_DAILY_SCHEMA = pa.DataFrameSchema(
    columns={
        "grid_lat": pa.Column(
            float,
            nullable=False,
            required=False,
            checks=[
                pa.Check.ge(KARNATAKA_LAT_MIN),
                pa.Check.le(KARNATAKA_LAT_MAX),
            ],
            coerce=True,
        ),
        "grid_lon": pa.Column(
            float,
            nullable=False,
            required=False,
            checks=[
                pa.Check.ge(KARNATAKA_LON_MIN),
                pa.Check.le(KARNATAKA_LON_MAX),
            ],
            coerce=True,
        ),
        "date": pa.Column(pa.DateTime, nullable=False, coerce=True),
        "precipitation_sum": pa.Column(
            float,
            nullable=False,
            checks=[pa.Check.ge(0.0)],
            coerce=True,
        ),
        "et0_fao_evapotranspiration": pa.Column(
            float,
            nullable=False,
            checks=[pa.Check.ge(ET0_MIN_MM), pa.Check.le(ET0_MAX_MM)],
            coerce=True,
        ),
        "temperature_2m_mean": pa.Column(float, nullable=False, coerce=True),
        "soil_moisture_28_to_100cm_mean": pa.Column(float, nullable=False, coerce=True),
        "source": pa.Column(str, nullable=False, required=False, coerce=True),
    },
    strict=True,
    coerce=True,
)


def validate_telemetry_6h(df: pd.DataFrame | pl.DataFrame) -> pd.DataFrame:
    """Validate 6-hourly groundwater telemetry against ``TELEMETRY_6H_SCHEMA``."""
    return TELEMETRY_6H_SCHEMA.validate(_to_pandas(df))


def validate_telemetry_daily(df: pd.DataFrame | pl.DataFrame) -> pd.DataFrame:
    """Validate aggregated daily groundwater telemetry against ``TELEMETRY_DAILY_SCHEMA``."""
    return TELEMETRY_DAILY_SCHEMA.validate(_to_pandas(df))


def validate_weather_daily(df: pd.DataFrame | pl.DataFrame) -> pd.DataFrame:
    """Validate daily weather features against ``WEATHER_DAILY_SCHEMA``."""
    return WEATHER_DAILY_SCHEMA.validate(_to_pandas(df))
