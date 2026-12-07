"""Provider quirks: small, provider-specific compatibility fixes.

The core proxy is byte-faithful. A quirk is the documented exception: it exists only to make a
standard agent work with a provider that deviates from the protocol the agent speaks. Quirks are
enabled per provider (config `quirks: [...]`, or auto-detected), keep their own state across
requests, and must never raise into the request path.

Interface (all optional to act on):
  patch_request(body)  -> new bytes, or None when unchanged
  observe_json(body)   -> learn from a non-streaming response body
  stream_observer()    -> object with feed(bytes) to learn from a streaming response
"""

from __future__ import annotations

import json
from collections import OrderedDict
from typing import Any, Protocol

from inferno.config import ProviderConfig
from inferno.observability.logs import logger


class StreamObserver(Protocol):
    def feed(self, chunk: bytes) -> None: ...


class ProviderQuirk(Protocol):
    name: str

    def patch_request(self, body: bytes) -> bytes | None: ...

    def observe_json(self, body: bytes) -> None: ...

    def stream_observer(self) -> StreamObserver | None: ...


# -- Gemini thought signatures ---------------------------------------------------------------

SKIP_SIGNATURE = "skip_thought_signature_validator"  # Google's documented fallback sentinel
MAX_SIGNATURES = 20_000


def _signature(tool_call: dict[str, Any]) -> str | None:
    extra = tool_call.get("extra_content")
    google = extra.get("google") if isinstance(extra, dict) else None
    sig = google.get("thought_signature") if isinstance(google, dict) else None
    return sig if isinstance(sig, str) and sig else None


class GeminiThoughtSignatures:
    """Round-trips Gemini 3 `thought_signature`s that OpenAI-compatible agents drop.

    Gemini returns a signature on tool calls in `tool_calls[i].extra_content.google`; it rejects the
    next turn (400 "missing a thought_signature") unless that signature is sent back on the same
    assistant tool call. Most OpenAI clients (OpenCode's AI SDK, Copilot, Codex) drop the field.

    We remember signatures by tool-call id as responses pass through, and re-attach them to the
    assistant messages in later requests. When a signature is unknown (e.g. after a proxy restart),
    the first tool call of that assistant message gets Google's skip sentinel instead.
    """

    name = "gemini_thought_signatures"

    def __init__(self) -> None:
        self._cache: OrderedDict[str, str] = OrderedDict()

    # learning ------------------------------------------------------------------------------

    def remember(self, call_id: str, signature: str) -> None:
        self._cache[call_id] = signature
        self._cache.move_to_end(call_id)
        while len(self._cache) > MAX_SIGNATURES:
            self._cache.popitem(last=False)

    def observe_json(self, body: bytes) -> None:
        try:
            obj = json.loads(body)
            for choice in obj.get("choices") or []:
                message = choice.get("message") or {}
                for tc in message.get("tool_calls") or []:
                    sig = _signature(tc)
                    if sig and isinstance(tc.get("id"), str):
                        self.remember(tc["id"], sig)
        except Exception:  # noqa: BLE001 - analytics-style side channel; never break the request
            logger.debug("gemini signature capture skipped (non-JSON or unexpected shape)")

    def stream_observer(self) -> "_GeminiStreamObserver":
        return _GeminiStreamObserver(self)

    # patching ------------------------------------------------------------------------------

    def patch_request(self, body: bytes) -> bytes | None:
        try:
            obj = json.loads(body)
        except ValueError:
            return None
        messages = obj.get("messages") if isinstance(obj, dict) else None
        if not isinstance(messages, list):
            return None
        changed = False
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                changed |= self._patch_message(msg)
        if not changed:
            return None
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    def _patch_message(self, msg: dict[str, Any]) -> bool:
        calls = [tc for tc in msg.get("tool_calls") or [] if isinstance(tc, dict)]
        if not calls:
            return False
        changed = False
        for tc in calls:
            if _signature(tc) is None and (sig := self._cache.get(str(tc.get("id")))):
                _set_signature(tc, sig)
                changed = True
        if not any(_signature(tc) for tc in calls):
            _set_signature(calls[0], SKIP_SIGNATURE)  # only the first call needs one
            changed = True
        return changed


def _set_signature(tool_call: dict[str, Any], signature: str) -> None:
    extra = tool_call.setdefault("extra_content", {})
    if not isinstance(extra, dict):
        extra = tool_call["extra_content"] = {}
    google = extra.setdefault("google", {})
    if not isinstance(google, dict):
        google = extra["google"] = {}
    google["thought_signature"] = signature


class _GeminiStreamObserver:
    """Reads `data:` lines of an OpenAI-style SSE stream and records tool-call signatures.

    Gemini may omit `index` on streamed tool calls, so position in the list is the fallback key
    linking a call's id (first delta) to its signature (same or a later delta).
    """

    def __init__(self, owner: GeminiThoughtSignatures) -> None:
        self._owner = owner
        self._buffer = b""
        self._ids: dict[tuple[int, int], str] = {}

    def feed(self, chunk: bytes) -> None:
        self._buffer += chunk
        *lines, self._buffer = self._buffer.split(b"\n")
        for line in lines:
            line = line.strip()
            if line.startswith(b"data:"):
                self._handle(line[5:].strip())

    def _handle(self, data: bytes) -> None:
        if not data or data == b"[DONE]":
            return
        try:
            obj = json.loads(data)
        except ValueError:
            return
        for choice in obj.get("choices") or []:
            delta = choice.get("delta") or {}
            c_idx = choice.get("index", 0)
            for pos, tc in enumerate(delta.get("tool_calls") or []):
                key = (c_idx, tc.get("index", pos))
                if isinstance(tc.get("id"), str):
                    self._ids[key] = tc["id"]
                sig = _signature(tc)
                if sig and key in self._ids:
                    self._owner.remember(self._ids[key], sig)


# -- registry --------------------------------------------------------------------------------

QUIRKS: dict[str, type] = {GeminiThoughtSignatures.name: GeminiThoughtSignatures}


def build_quirks(config: ProviderConfig) -> list[ProviderQuirk]:
    """Quirks named in config, plus auto-detected ones (Gemini's OpenAI endpoint)."""
    names = list(config.quirks)
    if (
        config.protocol == "openai"
        and "generativelanguage.googleapis.com" in config.base_url
        and GeminiThoughtSignatures.name not in names
    ):
        names.append(GeminiThoughtSignatures.name)
    quirks: list[ProviderQuirk] = []
    for name in names:
        cls = QUIRKS.get(name)
        if cls is None:
            raise ValueError(f"provider {config.name!r}: unknown quirk {name!r}")
        quirks.append(cls())
    return quirks
