"""HTTP routes for observability: /healthz, /stats, /stats/recent."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Query

from inferno.observability.recorder import Recorder


def build_router(recorder: Recorder) -> APIRouter:
    """Build the observability router bound to ``recorder``."""
    router = APIRouter(tags=["observability"])

    @router.get("/healthz")
    async def healthz() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok"}

    @router.get("/stats")
    async def stats() -> dict[str, Any]:
        """Aggregate request statistics."""
        return recorder.stats()

    @router.get("/stats/recent")
    async def recent(limit: int = Query(50, ge=1, le=500)) -> dict[str, Any]:
        """Most recent request records, newest first."""
        return {"data": recorder.recent(limit)}

    @router.get("/bench/label")
    async def get_label() -> dict[str, Any]:
        """The benchmark label currently stamped on new requests."""
        return {"label": recorder.label}

    @router.post("/bench/label")
    async def set_label(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        """Set (`{"label": "run/task"}`) or clear (`{"label": null}`) the benchmark label."""
        label = payload.get("label")
        recorder.set_label(label if isinstance(label, str) else None)
        return {"label": recorder.label}

    return router
