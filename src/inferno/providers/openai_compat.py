"""Adapter for OpenAI-compatible providers (Gemini, Groq, Cerebras, OpenRouter, Cloudflare...)."""

from __future__ import annotations

import httpx

from inferno.models import ProxyRequest, Target
from inferno.providers.base import ProviderAdapter
from inferno.providers.common import (
    MissingCredentials,
    error_payload,
    inject_key,
    upstream_headers,
    upstream_timeout,
    upstream_url,
)

__all__ = ["MissingCredentials", "OpenAICompatAdapter"]


class OpenAICompatAdapter(ProviderAdapter):
    """Builds upstream requests for `protocol: openai` providers.

    `base_url` already includes the version segment (e.g. `.../openai/v1`); `req.path` is
    relative to it (e.g. `/chat/completions`).
    """

    protocol = "openai"

    def build_request(
        self, client: httpx.AsyncClient, req: ProxyRequest, target: Target, body: bytes
    ) -> httpx.Request:
        inject = self.config.auth == "inject"
        headers = upstream_headers(req.headers, strip_auth=inject)
        if inject:
            headers["authorization"] = f"Bearer {inject_key(self.config)}"
        headers.update({k.lower(): v for k, v in self.config.extra_headers.items()})
        return client.build_request(
            req.method,
            upstream_url(self.config, req.path, req.query),
            headers=headers,
            content=body,
            timeout=upstream_timeout(self.config),
        )

    def error_body(self, message: str, code: str = "inferno_error") -> dict:
        return error_payload(self.protocol, message, code)
