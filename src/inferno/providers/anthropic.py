"""Adapter for Anthropic Messages API providers (api.anthropic.com or compatible)."""

from __future__ import annotations

import httpx

from inferno.models import ProxyRequest, Target
from inferno.providers.base import ProviderAdapter
from inferno.providers.common import (
    error_payload,
    inject_key,
    upstream_headers,
    upstream_timeout,
    upstream_url,
)

DEFAULT_ANTHROPIC_VERSION = "2023-06-01"


class AnthropicAdapter(ProviderAdapter):
    """Builds upstream requests for `protocol: anthropic` providers.

    `req.path` is the full API path (e.g. `/v1/messages`) appended to `base_url`.
    """

    protocol = "anthropic"

    def build_request(
        self, client: httpx.AsyncClient, req: ProxyRequest, target: Target, body: bytes
    ) -> httpx.Request:
        inject = self.config.auth == "inject"
        headers = upstream_headers(req.headers, strip_auth=inject)
        if inject:
            headers["x-api-key"] = inject_key(self.config)
            headers.setdefault("anthropic-version", DEFAULT_ANTHROPIC_VERSION)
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
