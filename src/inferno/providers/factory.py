"""Build one ProviderAdapter per configured provider."""

from __future__ import annotations

from inferno.config import Settings
from inferno.providers.anthropic import AnthropicAdapter
from inferno.providers.base import ProviderAdapter
from inferno.providers.openai_compat import OpenAICompatAdapter

ADAPTERS: dict[str, type[ProviderAdapter]] = {
    "anthropic": AnthropicAdapter,
    "openai": OpenAICompatAdapter,
}


def build_adapters(settings: Settings) -> dict[str, ProviderAdapter]:
    """Map provider name -> adapter instance, chosen by the provider's protocol."""
    return {p.name: ADAPTERS[p.protocol](p) for p in settings.providers}
