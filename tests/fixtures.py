"""Recorded-style payloads and a recording mock upstream for the Inferno test suite.

Payloads mimic real provider responses (field names, ordering, ids) closely enough that the
proxy's byte-faithfulness and the usage taps are exercised realistically.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

# ---------------------------------------------------------------------------
# Anthropic: non-stream message with a tool_use block
# ---------------------------------------------------------------------------

ANTHROPIC_TOOL_USE_ID = "toolu_01A09q90qw90lq917835lq9F"

ANTHROPIC_MESSAGE_RESPONSE: dict[str, Any] = {
    "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-4-5-20250929",
    "content": [
        {"type": "text", "text": "I'll read the file to see what's going on — café ✓."},
        {
            "type": "tool_use",
            "id": ANTHROPIC_TOOL_USE_ID,
            "name": "Read",
            "input": {"file_path": "/repo/src/app.py"},
        },
    ],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {
        "input_tokens": 2095,
        "cache_creation_input_tokens": 512,
        "cache_read_input_tokens": 18000,
        "output_tokens": 503,
        "service_tier": "standard",
    },
}

# Deliberately non-compact formatting so any re-serialization by the proxy is detectable.
ANTHROPIC_MESSAGE_RESPONSE_BYTES: bytes = json.dumps(
    ANTHROPIC_MESSAGE_RESPONSE, ensure_ascii=False, indent=1
).encode("utf-8")

ANTHROPIC_MESSAGE_USAGE = {
    "input_tokens": 2095,
    "output_tokens": 503,
    "cache_creation_input_tokens": 512,
    "cache_read_input_tokens": 18000,
}

# A typical Claude Code request body (pretty-printed + unknown fields, to detect re-serialization).
ANTHROPIC_REQUEST: dict[str, Any] = {
    "model": "claude-sonnet-4-5-20250929",
    "max_tokens": 32000,
    "system": [
        {
            "type": "text",
            "text": "You are Claude Code.",
            "cache_control": {"type": "ephemeral"},
        }
    ],
    "messages": [
        {"role": "user", "content": "Fix the bug in app.py — naïve résumé parsing"},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Let me look."}],
        },
        {"role": "user", "content": [{"type": "text", "text": "go on"}]},
    ],
    "tools": [
        {
            "name": "Read",
            "description": "Read a file",
            "input_schema": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
        },
        {
            "name": "Bash",
            "description": "Run a command",
            "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}},
        },
    ],
    "metadata": {"user_id": "user_abc_account__session_123"},
    "some_future_field": {"nested": [1, 2, 3]},
    "stream": False,
}


def anthropic_request_bytes(**overrides: Any) -> bytes:
    body = dict(ANTHROPIC_REQUEST)
    body.update(overrides)
    # indent + ensure_ascii=True: a proxy that re-dumps compactly / with ensure_ascii=False differs
    return json.dumps(body, indent=2).encode("utf-8")


# ---------------------------------------------------------------------------
# Anthropic: SSE stream (raw byte chunks, as they'd arrive off the wire)
# ---------------------------------------------------------------------------


def _ev(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n".encode()


ANTHROPIC_SSE_EVENTS: list[bytes] = [
    _ev(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": "msg_01Stream9xYz",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5-20250929",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 472,
                    "cache_creation_input_tokens": 1024,
                    "cache_read_input_tokens": 20480,
                    "output_tokens": 1,
                },
            },
        },
    ),
    _ev(
        "content_block_start",
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    ),
    _ev("ping", {"type": "ping"}),
    _ev(
        "content_block_delta",
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Okay — "}},
    ),
    _ev(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "let me check the café 🔥 file."},
        },
    ),
    _ev("content_block_stop", {"type": "content_block_stop", "index": 0}),
    _ev(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_01T1x1fJ34qAmk2tNTrN7Up6",
                "name": "Read",
                "input": {},
            },
        },
    ),
    _ev(
        "content_block_delta",
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": ""}},
    ),
    _ev(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"file_pa'},
        },
    ),
    _ev(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": 'th": "/repo/app.py"}'},
        },
    ),
    _ev("content_block_stop", {"type": "content_block_stop", "index": 1}),
    _ev(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 89},
        },
    ),
    _ev("message_stop", {"type": "message_stop"}),
]

ANTHROPIC_SSE_EVENT_COUNT = len(ANTHROPIC_SSE_EVENTS)

# Wire chunks deliberately do NOT align with event boundaries.
_anth_all = b"".join(ANTHROPIC_SSE_EVENTS)
ANTHROPIC_SSE_CHUNKS: list[bytes] = [
    _anth_all[0:57],
    _anth_all[57:400],
    _anth_all[400:401],
    _anth_all[401:999],
    _anth_all[999:1500],
    _anth_all[1500:],
]
assert b"".join(ANTHROPIC_SSE_CHUNKS) == _anth_all
ANTHROPIC_SSE_BYTES: bytes = _anth_all

ANTHROPIC_SSE_USAGE = {
    "input_tokens": 472,
    "output_tokens": 89,
    "cache_creation_input_tokens": 1024,
    "cache_read_input_tokens": 20480,
}
ANTHROPIC_SSE_STOP = "tool_use"

ANTHROPIC_SSE_ERROR_EVENT = _ev(
    "error", {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
)

ANTHROPIC_RATE_LIMIT_BODY = (
    b'{"type":"error","error":{"type":"rate_limit_error","message":"Number of request tokens '
    b'has exceeded your per-minute rate limit"},"request_id":"req_011CSHoEeqs5C35K2UUqR7Fy"}'
)

ANTHROPIC_COUNT_TOKENS_RESPONSE = b'{"input_tokens":2095}'

# ---------------------------------------------------------------------------
# OpenAI chat completions: non-stream with tool_calls
# ---------------------------------------------------------------------------

OPENAI_CHAT_RESPONSE: dict[str, Any] = {
    "id": "chatcmpl-B9MHDbslfkBeAs8l4bebGdFOJ6PeG",
    "object": "chat.completion",
    "created": 1741570283,
    "model": "llama-3.3-70b-versatile",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_FthC9qRpsL5kBpwwyw6c7j4k",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"path\": \"src/app.py\"}",
                        },
                    }
                ],
                "refusal": None,
            },
            "logprobs": None,
            "finish_reason": "tool_calls",
        }
    ],
    "usage": {
        "prompt_tokens": 1117,
        "completion_tokens": 46,
        "total_tokens": 1163,
        "prompt_tokens_details": {"cached_tokens": 0},
    },
    "system_fingerprint": "fp_fcfc6b0f1e",
    "x_groq": {"id": "req_01jnqb7w0bfh0r3xzv4a3dsk8a"},
}
OPENAI_CHAT_RESPONSE_BYTES: bytes = json.dumps(OPENAI_CHAT_RESPONSE, indent=2).encode()
OPENAI_CHAT_USAGE = {"input_tokens": 1117, "output_tokens": 46}

OPENAI_REQUEST: dict[str, Any] = {
    "model": "auto",
    "messages": [
        {"role": "system", "content": "You are OpenCode, a coding agent."},
        {"role": "user", "content": "Explain the bug — naïve ✓ 日本語"},
    ],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        },
    ],
    "temperature": 0.2,
    "max_tokens": 4096,
    "x_unknown_vendor_field": {"keep": True, "list": [1, "two", None]},
    "stream": False,
}


def openai_request_bytes(**overrides: Any) -> bytes:
    body = dict(OPENAI_REQUEST)
    body.update(overrides)
    return json.dumps(body, indent=2, ensure_ascii=False).encode("utf-8")


# ---------------------------------------------------------------------------
# OpenAI: SSE stream with tool_call deltas + final usage chunk + [DONE]
# ---------------------------------------------------------------------------


def _oa(data: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n".encode()


_OA_BASE = {
    "id": "chatcmpl-stream123",
    "object": "chat.completion.chunk",
    "created": 1741570300,
    "model": "llama-3.1-8b-instant",
    "system_fingerprint": "fp_abc",
}


def _oa_chunk(choices: list[dict[str, Any]], **extra: Any) -> bytes:
    d = dict(_OA_BASE)
    d["choices"] = choices
    d.update(extra)
    return _oa(d)


OPENAI_SSE_EVENTS: list[bytes] = [
    _oa_chunk([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]),
    _oa_chunk([{"index": 0, "delta": {"content": "Looking at the café "}, "finish_reason": None}]),
    _oa_chunk([{"index": 0, "delta": {"content": "file 🔥…"}, "finish_reason": None}]),
    _oa_chunk(
        [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_DdmO9pD3xa9XTPNJ32zg2hcA",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": ""},
                        }
                    ]
                },
                "finish_reason": None,
            }
        ]
    ),
    _oa_chunk(
        [
            {
                "index": 0,
                "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\"pa"}}]},
                "finish_reason": None,
            }
        ]
    ),
    _oa_chunk(
        [
            {
                "index": 0,
                "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "th\": \"a.py\"}"}}]},
                "finish_reason": None,
            }
        ]
    ),
    _oa_chunk([{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]),
    _oa_chunk([], usage={"prompt_tokens": 812, "completion_tokens": 64, "total_tokens": 876}),
    b"data: [DONE]\n\n",
]
OPENAI_SSE_JSON_EVENT_COUNT = len(OPENAI_SSE_EVENTS) - 1  # excluding [DONE]

_oa_all = b"".join(OPENAI_SSE_EVENTS)
OPENAI_SSE_CHUNKS: list[bytes] = [_oa_all[0:10], _oa_all[10:300], _oa_all[300:777], _oa_all[777:]]
assert b"".join(OPENAI_SSE_CHUNKS) == _oa_all
OPENAI_SSE_BYTES: bytes = _oa_all
OPENAI_SSE_USAGE = {"input_tokens": 812, "output_tokens": 64}
OPENAI_SSE_STOP = "tool_calls"

OPENAI_RATE_LIMIT_BODY = (
    b'{"error":{"message":"Rate limit reached for model `llama-3.3-70b-versatile`",'
    b'"type":"tokens","code":"rate_limit_exceeded"}}'
)

# ---------------------------------------------------------------------------
# Recording mock upstream
# ---------------------------------------------------------------------------


@dataclass
class RecordedRequest:
    method: str
    url: httpx.URL
    headers: httpx.Headers
    body: bytes

    @property
    def path(self) -> str:
        return self.url.path

    def json(self) -> Any:
        return json.loads(self.body)


Reply = Callable[[httpx.Request], Any]


async def sse_stream(chunks: list[bytes], delay: float = 0.0):
    for i, c in enumerate(chunks):
        if delay and i:
            await asyncio.sleep(delay)
        yield c


def json_reply(
    body: bytes | dict[str, Any], status: int = 200, headers: dict[str, str] | None = None
) -> Reply:
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()

    def _r(_req: httpx.Request) -> httpx.Response:
        h = {"content-type": "application/json"}
        h.update(headers or {})
        return httpx.Response(status, headers=h, content=raw)

    return _r


def sse_reply(chunks: list[bytes], delay: float = 0.0, headers: dict[str, str] | None = None) -> Reply:
    def _r(_req: httpx.Request) -> httpx.Response:
        h = {"content-type": "text/event-stream; charset=utf-8", "cache-control": "no-cache"}
        h.update(headers or {})
        return httpx.Response(200, headers=h, content=sse_stream(chunks, delay))

    return _r


def raise_reply(exc_factory: Callable[[httpx.Request], Exception]) -> Reply:
    def _r(req: httpx.Request) -> httpx.Response:
        raise exc_factory(req)

    return _r


def connect_error(req: httpx.Request) -> Exception:
    return httpx.ConnectError("[Errno 111] Connection refused", request=req)


def read_timeout(req: httpx.Request) -> Exception:
    return httpx.ReadTimeout("timed out", request=req)


@dataclass
class MockUpstream:
    """httpx.MockTransport that records every request it receives.

    Routing: the first registered (suffix, reply) whose suffix the URL path ends with wins;
    otherwise `default` is used. Set replies via `.on(path_suffix, reply)` or `.default`.
    """

    default: Reply | None = None
    routes: list[tuple[str, Reply]] = field(default_factory=list)
    requests: list[RecordedRequest] = field(default_factory=list)

    def on(self, path_suffix: str, reply: Reply) -> "MockUpstream":
        self.routes.insert(0, (path_suffix, reply))
        return self

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        body = await request.aread()
        self.requests.append(
            RecordedRequest(request.method, request.url, httpx.Headers(request.headers), body)
        )
        for suffix, reply in self.routes:
            if request.url.path.endswith(suffix):
                return reply(request)
        if self.default is not None:
            return self.default(request)
        return httpx.Response(
            404, json={"mock": "no route", "path": request.url.path}
        )

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    @property
    def last(self) -> RecordedRequest:
        assert self.requests, "upstream received no request"
        return self.requests[-1]
