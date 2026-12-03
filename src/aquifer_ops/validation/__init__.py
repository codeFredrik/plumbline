"""Validation, Pandera schemas, sensor health scoring, and curated persistence."""

from __future__ import annotations

from typing import Any

_PANDERA_EXPORTS = {
    "TELEMETRY_6H_SCHEMA",
    "TELEMETRY_DAILY_SCHEMA",
    "WEATHER_DAILY_SCHEMA",
    "validate_telemetry_6h",
    "validate_telemetry_daily",
    "validate_weather_daily",
}

_SENSOR_HEALTH_EXPORTS = {
    "SensorHealthResult",
    "ValidationPaths",
    "aggregate_telemetry_daily",
    "build_quarantine_audit",
    "compute_sensor_health",
    "load_bengaluru_stations",
    "persist_curated",
    "prepare_active_weather",
    "quarantine_6h_jumps",
    "quarantine_daily_jumps",
    "run_validation_pipeline",
}

__all__ = [
    "TELEMETRY_6H_SCHEMA",
    "TELEMETRY_DAILY_SCHEMA",
    "WEATHER_DAILY_SCHEMA",
    "SensorHealthResult",
    "ValidationPaths",
    "aggregate_telemetry_daily",
    "build_quarantine_audit",
    "compute_sensor_health",
    "load_bengaluru_stations",
    "persist_curated",
    "prepare_active_weather",
    "quarantine_6h_jumps",
    "quarantine_daily_jumps",
    "run_validation_pipeline",
    "validate_telemetry_6h",
    "validate_telemetry_daily",
    "validate_weather_daily",
]


def __getattr__(name: str) -> Any:
    if name in _PANDERA_EXPORTS:
        from aquifer_ops.validation import pandera_schemas

        return getattr(pandera_schemas, name)
    if name in _SENSOR_HEALTH_EXPORTS:
        from aquifer_ops.validation import sensor_health

        return getattr(sensor_health, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
