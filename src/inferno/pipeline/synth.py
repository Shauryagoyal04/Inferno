"""Build a complete assistant text reply in the agent's protocol, without any model.

Used when a stage answers a step itself (Handled). Streaming requests get a valid SSE stream,
others a JSON body, so the agent cannot tell the reply did not come from a provider.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from inferno.pipeline.base import Handled

SSE_HEADERS = {"content-type": "text/event-stream", "cache-control": "no-cache"}
JSON_HEADERS = {"content-type": "application/json"}


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def openai_reply(text: str, model: str, stream: bool, include_usage: bool) -> Handled:
    rid, created = f"chatcmpl-inferno-{uuid.uuid4().hex[:16]}", int(time.time())
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if not stream:
        body = {"id": rid, "object": "chat.completion", "created": created, "model": model,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}],
                "usage": usage}
        return Handled(200, _dump(body).encode(), dict(JSON_HEADERS), model=model)

    def chunk(choices: list[dict[str, Any]], **extra: Any) -> str:
        obj = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
               "choices": choices, **extra}
        return f"data: {_dump(obj)}\n\n"

    parts = [
        chunk([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]),
        chunk([{"index": 0, "delta": {"content": text}, "finish_reason": None}]),
        chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}]),
    ]
    if include_usage:
        parts.append(chunk([], usage=usage))
    parts.append("data: [DONE]\n\n")
    return Handled(200, "".join(parts).encode(), dict(SSE_HEADERS), model=model)


def anthropic_reply(text: str, model: str, stream: bool) -> Handled:
    mid = f"msg_inferno_{uuid.uuid4().hex[:16]}"
    if not stream:
        body = {"id": mid, "type": "message", "role": "assistant", "model": model,
                "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}
        return Handled(200, _dump(body).encode(), dict(JSON_HEADERS), model=model)

    def ev(name: str, data: dict[str, Any]) -> str:
        return f"event: {name}\ndata: {_dump(data)}\n\n"

    parts = [
        ev("message_start", {"type": "message_start", "message": {
            "id": mid, "type": "message", "role": "assistant", "model": model, "content": [],
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0}}}),
        ev("content_block_start", {"type": "content_block_start", "index": 0,
                                   "content_block": {"type": "text", "text": ""}}),
        ev("content_block_delta", {"type": "content_block_delta", "index": 0,
                                   "delta": {"type": "text_delta", "text": text}}),
        ev("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ev("message_delta", {"type": "message_delta",
                             "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                             "usage": {"output_tokens": 0}}),
        ev("message_stop", {"type": "message_stop"}),
    ]
    return Handled(200, "".join(parts).encode(), dict(SSE_HEADERS), model=model)


def reply(protocol: str, body: dict[str, Any], text: str, model: str) -> Handled:
    stream = bool(body.get("stream"))
    if protocol == "anthropic":
        return anthropic_reply(text, model, stream)
    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    return openai_reply(text, model, stream, include_usage)
