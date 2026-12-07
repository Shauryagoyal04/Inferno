"""Helpers shared by provider adapters: header filtering, error payloads, credential errors."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import httpx

from inferno.config import ProviderConfig

HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)
_DROP_REQUEST = HOP_BY_HOP | {"host", "content-length", "accept-encoding"}
_DROP_RESPONSE = HOP_BY_HOP | {"content-length", "content-encoding"}
CLIENT_AUTH_HEADERS = frozenset({"authorization", "x-api-key", "api-key", "x-goog-api-key"})


class MissingCredentials(Exception):
    """An `auth: inject` provider has no key in its environment variable."""

    def __init__(self, provider: str, env_var: str | None) -> None:
        self.provider = provider
        self.env_var = env_var
        where = f"environment variable {env_var}" if env_var else "api_key_env (not configured)"
        super().__init__(f"no API key for provider {provider!r}: set {where}")
        self.message = str(self)


def _is_dropped_request_header(name: str) -> bool:
    return name in _DROP_REQUEST or name.startswith("proxy-")


def upstream_headers(client_headers: Mapping[str, str], *, strip_auth: bool) -> dict[str, str]:
    """Client headers minus hop-by-hop/host/length/encoding; `accept-encoding: identity` added."""
    out = {
        k: v
        for k, v in client_headers.items()
        if not _is_dropped_request_header(k) and not (strip_auth and k in CLIENT_AUTH_HEADERS)
    }
    out["accept-encoding"] = "identity"
    return out


def response_headers(headers: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Upstream response headers to forward to the client (multi-valued headers preserved)."""
    return [(k, v) for k, v in headers if k.lower() not in _DROP_RESPONSE]


def inject_key(config: ProviderConfig) -> str:
    """Return the provider's key from env, or raise MissingCredentials."""
    key = config.api_key()
    if not key:
        raise MissingCredentials(config.name, config.api_key_env)
    return key


def upstream_timeout(config: ProviderConfig) -> httpx.Timeout:
    """Per-provider timeout: the configured read timeout, fixed connect/write/pool."""
    return httpx.Timeout(connect=10.0, read=config.timeout_seconds, write=60.0, pool=10.0)


def upstream_url(config: ProviderConfig, path: str, query: str) -> str:
    """base_url + path (+ ?query)."""
    url = config.base_url + (path if path.startswith("/") else "/" + path)
    return f"{url}?{query}" if query else url


def error_payload(protocol: str, message: str, code: str = "inferno_error") -> dict:
    """Inferno-originated error JSON in the given protocol's format (SPEC hard rule 6)."""
    if protocol == "anthropic":
        return {"type": "error", "error": {"type": "api_error", "message": message}}
    return {"error": {"message": message, "type": "inferno_error", "code": code}}
