"""OpenAI-compatible ingress (OpenCode and other agents, baseURL = .../openai/v1)."""

from __future__ import annotations

from fastapi import APIRouter, Request
from starlette.responses import JSONResponse, Response

from inferno.forwarder import Forwarder
from inferno.ingress.common import ALL_METHODS, to_proxy_request
from inferno.registry import ModelRegistry

PREFIX = "/openai/v1"


def build_router(forwarder: Forwarder, registry: ModelRegistry) -> APIRouter:
    """Chat completions, the virtual model list, and a `/openai/v1/*` catch-all."""
    router = APIRouter(prefix=PREFIX, tags=["openai"])

    async def forward(request: Request, path: str) -> Response:
        return await forwarder.handle(await to_proxy_request(request, "openai", path))

    @router.post("/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await forward(request, "/chat/completions")

    @router.get("/models")
    async def list_models() -> JSONResponse:
        data = [
            {"id": name, "object": "model", "owned_by": "inferno", "created": 0}
            for name in registry.list_models("openai")
        ]
        return JSONResponse({"object": "list", "data": data})

    @router.api_route("/{path:path}", methods=ALL_METHODS, include_in_schema=False)
    async def catch_all(request: Request, path: str) -> Response:
        return await forward(request, f"/{path}")

    return router
