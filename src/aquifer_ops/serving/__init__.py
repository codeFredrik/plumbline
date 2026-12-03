"""FastAPI serving backend and interactive stress dashboard for AquiferOps-BLR."""

from __future__ import annotations

from typing import Any

__all__ = ["app", "export_serving_bundle"]


def __getattr__(name: str) -> Any:
    if name == "app":
        from aquifer_ops.serving.api import app

        return app
    if name == "export_serving_bundle":
        from aquifer_ops.serving.export_bundle import export_serving_bundle

        return export_serving_bundle
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
