"""FastAPI application factory: wires settings, registry, adapters, pipeline and routers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from inferno import __version__
from inferno.config import Settings, load_settings
from inferno.forwarder import Forwarder
from inferno.ingress import anthropic as anthropic_ingress
from inferno.ingress import openai as openai_ingress
from inferno.observability import routes as observability_routes
from inferno.observability.logs import setup_logging
from inferno.observability.recorder import Recorder
from inferno.pipeline.base import Pipeline
from inferno.pipeline.factory import build_pipeline
from inferno.providers.factory import build_adapters
from inferno.registry import ModelRegistry

UPSTREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0)


def create_app(
    settings: Settings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    pipeline: Pipeline | None = None,
    recorder: Recorder | None = None,
) -> FastAPI:
    """Build the proxy app. `transport` lets tests replace the upstream network."""
    settings = settings or load_settings()
    setup_logging(settings.observability)
    recorder = recorder if recorder is not None else Recorder(settings)
    # Created here (not in lifespan) so the app works under httpx.ASGITransport without lifespan.
    client = httpx.AsyncClient(transport=transport, timeout=UPSTREAM_TIMEOUT)
    registry = ModelRegistry(settings)
    forwarder = Forwarder(
        settings=settings,
        registry=registry,
        adapters=build_adapters(settings),
        pipeline=pipeline or build_pipeline(settings, registry, client),
        recorder=recorder,
        client=client,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await client.aclose()

    app = FastAPI(title="Inferno", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.recorder = recorder
    app.state.registry = registry
    app.state.forwarder = forwarder
    app.include_router(observability_routes.build_router(recorder))
    app.include_router(openai_ingress.build_router(forwarder, registry))
    app.include_router(anthropic_ingress.build_router(forwarder))  # has the /v1/* catch-all
    return app
