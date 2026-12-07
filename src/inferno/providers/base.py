"""Provider adapter interface.

An adapter knows how to turn a (ProxyRequest, Target) into an upstream httpx.Request:
URL, headers (auth), body. It does NOT send it; the forwarder sends and streams.
Adding a provider = adding an adapter + a config entry. The core never changes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import httpx

from inferno.config import ProviderConfig
from inferno.models import ProxyRequest, Target
from inferno.providers.quirks import ProviderQuirk, build_quirks


class ProviderAdapter(ABC):
    protocol: str  # "anthropic" | "openai"

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self.quirks: list[ProviderQuirk] = build_quirks(config)

    @property
    def name(self) -> str:
        return self.config.name

    @abstractmethod
    def build_request(
        self, client: httpx.AsyncClient, req: ProxyRequest, target: Target, body: bytes
    ) -> httpx.Request:
        """Build the upstream request. `body` is the bytes to send (possibly model-rewritten)."""

    @abstractmethod
    def error_body(self, message: str, code: str = "inferno_error") -> dict:
        """Error JSON in this protocol's format (used for Inferno-originated errors)."""
