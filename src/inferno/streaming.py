"""Raw streaming relay (SPEC hard rule 2).

Upstream chunks are yielded to the client exactly as received. A copy of each chunk is fed to
a "tap" (e.g. an SSE usage parser) on the side. The upstream response is always closed, and a
completion callback fires exactly once with timing, size and the error type (if any).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from typing import Protocol

import anyio
import httpx

from inferno.observability.logs import logger

CLIENT_DISCONNECT = "client_disconnect"
UPSTREAM_STREAM_ERROR = "upstream_stream_error"


class Tap(Protocol):
    """Anything that observes a copy of the relayed bytes."""

    def feed(self, chunk: bytes) -> None: ...


OnComplete = Callable[[float | None, int, str | None], None]
"""Called once with (ttfb_ms, total_bytes, error_type or None)."""


def _upstream_chunks(response: httpx.Response) -> AsyncIterator[bytes]:
    # We ask upstream for `accept-encoding: identity`, so raw bytes are what the client
    # expects. If a provider compresses anyway we strip content-encoding from the response,
    # so the decoded stream must be relayed instead.
    encoding = response.headers.get("content-encoding", "identity").lower()
    return response.aiter_raw() if encoding == "identity" else response.aiter_bytes()


class _SafeTap:
    """Wraps a tap so analytics failures can never break the relay."""

    def __init__(self, tap: Tap) -> None:
        self._tap: Tap | None = tap

    def feed(self, chunk: bytes) -> None:
        if self._tap is None:
            return
        try:
            self._tap.feed(chunk)
        except Exception:  # noqa: BLE001 - analytics must not affect the response
            logger.exception("stream tap failed; disabling tap for this request")
            self._tap = None


async def relay(
    response: httpx.Response,
    tap: Tap,
    on_complete: OnComplete,
    *,
    started: float | None = None,
) -> AsyncIterator[bytes]:
    """Yield upstream chunks unchanged, feed the tap, then close upstream and report.

    `started` is the `time.perf_counter()` baseline for TTFB (default: now), so the caller can
    measure from when the upstream request was sent.
    """
    started = time.perf_counter() if started is None else started
    safe_tap = _SafeTap(tap)
    ttfb_ms: float | None = None
    total = 0
    error: str | None = None
    try:
        async for chunk in _upstream_chunks(response):
            if ttfb_ms is None:
                ttfb_ms = (time.perf_counter() - started) * 1000
            total += len(chunk)
            safe_tap.feed(chunk)
            yield chunk
    except (GeneratorExit, asyncio.CancelledError):
        error = CLIENT_DISCONNECT
        raise
    except httpx.HTTPError as exc:
        error = UPSTREAM_STREAM_ERROR
        logger.warning("upstream stream error: %s", type(exc).__name__)
    finally:
        with anyio.CancelScope(shield=True):
            await response.aclose()
        try:
            on_complete(ttfb_ms, total, error)
        except Exception:  # noqa: BLE001 - never mask the stream outcome
            logger.exception("stream completion callback failed")
