"""Token-usage extraction from provider responses.

Two entry points:

* :func:`extract_json_usage` for complete (non-streaming) JSON bodies.
* :class:`SSETap` for streaming responses: it is fed a *copy* of the raw upstream chunks
  and parses Server-Sent Events incrementally. It never alters or rebuilds the stream.

Plus :func:`summarize_request`, which extracts content-free metadata from a request body.

Nothing in this module raises on malformed input: bad data yields empty results.
"""

from __future__ import annotations

import json
import re
from typing import Any

from inferno.models import Usage

# Upper bound for one unterminated SSE line or one event's accumulated data. Anything larger is
# dropped (analytics only; the relayed stream itself is unaffected).
_MAX_PENDING_BYTES = 8 * 1024 * 1024

_LINE_END = re.compile(rb"\r\n|\r|\n")


def _as_int(value: Any) -> int | None:
    """Return ``value`` as an int if it is an integer (or integral float), else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _as_dict(value: Any) -> dict[str, Any]:
    """Return ``value`` if it is a dict, else an empty dict."""
    return value if isinstance(value, dict) else {}


def _error_type(error: Any) -> str:
    """Best-effort error type string from an ``error`` payload (dict or scalar)."""
    if isinstance(error, dict):
        for key in ("type", "code", "status"):
            val = error.get(key)
            if isinstance(val, (str, int)) and not isinstance(val, bool) and val != "":
                return str(val)
    return "error"


def _anthropic_usage(raw: Any, into: Usage) -> None:
    """Merge an Anthropic ``usage`` object into ``into`` (present integer fields win)."""
    usage = _as_dict(raw)
    for field in (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    ):
        val = _as_int(usage.get(field))
        if val is not None:
            setattr(into, field, val)


def _openai_usage(raw: Any, into: Usage) -> None:
    """Merge an OpenAI ``usage`` object into ``into`` (present integer fields win)."""
    usage = _as_dict(raw)
    prompt = _as_int(usage.get("prompt_tokens"))
    completion = _as_int(usage.get("completion_tokens"))
    cached = _as_int(_as_dict(usage.get("prompt_tokens_details")).get("cached_tokens"))
    if prompt is not None:
        into.input_tokens = prompt
    if completion is not None:
        into.output_tokens = completion
    if cached is not None:
        into.cache_read_input_tokens = cached
    total = _as_int(usage.get("total_tokens"))
    if total is not None and prompt is not None and completion is not None:
        hidden = total - prompt - completion
        into.thinking_tokens = hidden if hidden > 0 else None


def _openai_finish_reason(obj: dict[str, Any]) -> str | None:
    """``choices[0].finish_reason`` if it is a non-empty string."""
    choices = obj.get("choices")
    if isinstance(choices, list) and choices:
        reason = _as_dict(choices[0]).get("finish_reason")
        if isinstance(reason, str) and reason:
            return reason
    return None


def extract_json_usage(protocol: str, body: bytes) -> tuple[Usage, str | None]:
    """Extract ``(usage, stop_reason)`` from a non-streaming JSON response body.

    ``protocol`` is ``"anthropic"`` or ``"openai"``. Returns ``(Usage(), None)`` when the body
    is not JSON or carries no usable data. Never raises.
    """
    usage = Usage()
    try:
        obj = json.loads(body)
    except (ValueError, TypeError):
        return usage, None
    if not isinstance(obj, dict):
        return usage, None
    if protocol == "anthropic":
        _anthropic_usage(obj.get("usage"), usage)
        reason = obj.get("stop_reason")
        return usage, reason if isinstance(reason, str) and reason else None
    if protocol == "openai":
        _openai_usage(obj.get("usage"), usage)
        return usage, _openai_finish_reason(obj)
    return usage, None


class SSETap:
    """Incremental SSE parser that extracts usage, stop reason and errors from a stream.

    Feed raw upstream byte chunks (split anywhere) with :meth:`feed`; call :meth:`finish`
    once at the end. Only the unparsed remainder of the current line and the data of the
    current event are buffered. Never raises.

    Attributes:
        usage: Usage accumulated so far.
        stop_reason: Last stop / finish reason seen, if any.
        error_type: Type of an in-stream ``error`` event, if any.
        event_count: Number of dispatched (non-empty) SSE events.
        done: True once an OpenAI ``data: [DONE]`` sentinel was seen.
    """

    def __init__(self, protocol: str) -> None:
        self.protocol = protocol
        self.usage = Usage()
        self.stop_reason: str | None = None
        self.error_type: str | None = None
        self.event_count = 0
        self.done = False
        self._buf = b""
        self._event_name = ""
        self._data_lines: list[str] = []
        self._data_size = 0
        self._finished = False

    def feed(self, chunk: bytes) -> None:
        """Consume one raw chunk of the upstream stream."""
        if self._finished or not chunk:
            return
        try:
            # The previous remainder holds no line terminator except possibly a trailing "\r"
            # (kept in case "\n" follows), so the search can resume just before the new data.
            start = max(0, len(self._buf) - 1)
            self._buf += bytes(chunk)
            self._drain(start, final=False)
        except Exception:  # analytics must never break the relay
            self._reset_buffers()

    def finish(self) -> tuple[Usage, str | None]:
        """Flush any buffered input and return ``(usage, stop_reason)``. Idempotent."""
        if not self._finished:
            self._finished = True
            try:
                self._drain(0, final=True)
                if self._buf:
                    self._handle_line(self._buf)
                self._dispatch()
            except Exception:
                pass
            self._reset_buffers()
        return self.usage, self.stop_reason

    # -- line / event framing ---------------------------------------------------------------

    def _reset_buffers(self) -> None:
        self._buf = b""
        self._event_name = ""
        self._data_lines = []
        self._data_size = 0

    def _drain(self, start: int, *, final: bool) -> None:
        """Process every complete line in the buffer; keep the remainder."""
        buf = self._buf
        pos = 0
        search = start
        while True:
            m = _LINE_END.search(buf, search)
            if m is None:
                break
            if not final and m.group() == b"\r" and m.end() == len(buf):
                break  # may be the first half of "\r\n"; wait for more data
            self._handle_line(buf[pos : m.start()])
            pos = search = m.end()
        self._buf = buf[pos:]
        if len(self._buf) > _MAX_PENDING_BYTES:
            # Pathological unterminated line: drop it and the event it belongs to.
            self._reset_buffers()

    def _handle_line(self, raw: bytes) -> None:
        """Apply one SSE line (without terminator) to the current event."""
        if not raw:
            self._dispatch()
            return
        line = raw.decode("utf-8", errors="replace")
        if line.startswith(":"):
            return  # comment
        name, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        if name == "data":
            self._data_size += len(value)
            if self._data_size <= _MAX_PENDING_BYTES:
                self._data_lines.append(value)
        elif name == "event":
            self._event_name = value

    def _dispatch(self) -> None:
        """Finalize the current event (on a blank line or at end of stream)."""
        name, lines, oversized = self._event_name, self._data_lines, (
            self._data_size > _MAX_PENDING_BYTES
        )
        self._event_name = ""
        self._data_lines = []
        self._data_size = 0
        if not lines or oversized:
            return
        self.event_count += 1
        data = "\n".join(lines)
        if self.protocol == "openai":
            self._on_openai(data)
        elif self.protocol == "anthropic":
            self._on_anthropic(name, data)

    # -- protocol handlers -----------------------------------------------------------------

    def _on_anthropic(self, event_name: str, data: str) -> None:
        try:
            obj = json.loads(data)
        except ValueError:
            return
        if not isinstance(obj, dict):
            return
        kind = obj.get("type") if isinstance(obj.get("type"), str) else event_name
        if kind == "message_start":
            _anthropic_usage(_as_dict(obj.get("message")).get("usage"), self.usage)
        elif kind == "message_delta":
            _anthropic_usage(obj.get("usage"), self.usage)
            reason = _as_dict(obj.get("delta")).get("stop_reason")
            if isinstance(reason, str) and reason:
                self.stop_reason = reason
        elif kind == "error":
            self.error_type = _error_type(obj.get("error"))

    def _on_openai(self, data: str) -> None:
        if data.strip() == "[DONE]":
            self.done = True
            return
        try:
            obj = json.loads(data)
        except ValueError:
            return
        if not isinstance(obj, dict):
            return
        if obj.get("error") is not None:
            self.error_type = _error_type(obj.get("error"))
        if isinstance(obj.get("usage"), dict):
            _openai_usage(obj["usage"], self.usage)
        reason = _openai_finish_reason(obj)
        if reason is not None:
            self.stop_reason = reason


def summarize_request(protocol: str, json_obj: dict[str, Any] | None) -> dict[str, Any]:
    """Content-free request metadata: ``message_count``, ``tool_count``, ``tool_names``.

    ``message_count`` is None when there is no ``messages`` list; ``tool_count`` is None when
    there is no JSON body and 0 when the body declares no tools. Tool entries without a
    recognizable name are counted but not named. Never includes message content.
    """
    summary: dict[str, Any] = {"message_count": None, "tool_count": None, "tool_names": []}
    if not isinstance(json_obj, dict):
        return summary
    messages = json_obj.get("messages")
    if isinstance(messages, list):
        summary["message_count"] = len(messages)
    tools = json_obj.get("tools")
    if not isinstance(tools, list):
        summary["tool_count"] = 0
        return summary
    summary["tool_count"] = len(tools)
    names: list[str] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if protocol == "openai":
            name = _as_dict(tool.get("function")).get("name", tool.get("name"))
        else:
            name = tool.get("name")
        if isinstance(name, str) and name:
            names.append(name)
    summary["tool_names"] = names
    return summary
