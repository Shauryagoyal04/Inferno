"""Turn a Starlette request into a ProxyRequest (shared by both ingress routers)."""

from __future__ import annotations

import json
from typing import Any

from starlette.requests import Request

from inferno.config import Protocol
from inferno.models import ProxyRequest

ALL_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]


def _parse_json_object(body: bytes) -> dict[str, Any] | None:
    """Parsed body if it is a JSON object; None for anything else (never raises)."""
    if not body:
        return None
    try:
        obj = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def _merge_headers(raw: list[tuple[bytes, bytes]]) -> dict[str, str]:
    """Lower-cased headers; repeated headers (e.g. two anthropic-beta lines) joined with ', '."""
    merged: dict[str, str] = {}
    for k, v in raw:
        name, value = k.decode("latin-1").lower(), v.decode("latin-1")
        merged[name] = f"{merged[name]}, {value}" if name in merged else value
    return merged


async def to_proxy_request(request: Request, ingress: Protocol, path: str) -> ProxyRequest:
    """Build a ProxyRequest with the original body bytes and lower-cased headers."""
    body = await request.body()
    return ProxyRequest(
        request_id=ProxyRequest.new_id(),
        ingress=ingress,
        method=request.method,
        path=path,
        query=request.url.query,
        headers=_merge_headers(request.headers.raw),
        body=body,
        json=_parse_json_object(body),
    )
