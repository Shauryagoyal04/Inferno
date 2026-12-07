"""Anthropic Messages ingress (what Claude Code talks to via ANTHROPIC_BASE_URL)."""

from __future__ import annotations

from fastapi import APIRouter, Request
from starlette.responses import Response

from inferno.forwarder import Forwarder
from inferno.ingress.common import ALL_METHODS, to_proxy_request


def build_router(forwarder: Forwarder) -> APIRouter:
    """Messages endpoints, `/anthropic` prefix aliases, and a `/v1/*` catch-all.

    Include this router last: its catch-all would otherwise shadow more specific routes.
    """
    router = APIRouter(tags=["anthropic"])

    async def forward(request: Request, path: str) -> Response:
        return await forwarder.handle(await to_proxy_request(request, "anthropic", path))

    for prefix in ("", "/anthropic"):

        @router.post(f"{prefix}/v1/messages", include_in_schema=prefix == "")
        async def messages(request: Request) -> Response:
            return await forward(request, "/v1/messages")

        @router.post(f"{prefix}/v1/messages/count_tokens", include_in_schema=prefix == "")
        async def count_tokens(request: Request) -> Response:
            return await forward(request, "/v1/messages/count_tokens")

        @router.api_route(
            f"{prefix}/v1/{{path:path}}", methods=ALL_METHODS, include_in_schema=False
        )
        async def catch_all(request: Request, path: str) -> Response:
            return await forward(request, f"/v1/{path}")

    return router
