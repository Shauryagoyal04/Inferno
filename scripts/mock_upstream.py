#!/usr/bin/env python3
"""Mock LLM upstream for manual smoke testing of Inferno without any API key.

Emulates:
  * Anthropic Messages API   POST /v1/messages              (stream + non-stream; tool_use if tools given)
                              POST /v1/messages/count_tokens
  * OpenAI chat completions  POST /v1/chat/completions      (stream + non-stream; usage chunk; tool_calls)
                              GET  /v1/models

Run:   python scripts/mock_upstream.py --port 9999
Then:  INFERNO_CONFIG=config/inferno.mock.yaml MOCK_API_KEY=anything inferno serve
       curl -N localhost:8787/v1/messages -H 'content-type: application/json' -H 'x-api-key: x' \
            -d '{"model":"claude-sonnet-4-5","max_tokens":100,"stream":true,
                 "messages":[{"role":"user","content":"hi"}]}'

Special behaviour (via the last user message text):
  "please 429"  -> rate-limit error in the provider's format
  "please 500"  -> internal server error
  "please slow" -> 1s between SSE chunks
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

CHUNK_DELAY = 0.05
REPLY_TEXT = "Hello from the mock upstream! This reply is streamed in small pieces."

app = FastAPI(title="Inferno mock upstream")


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages or []):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            return " ".join(b.get("text", "") for b in c if isinstance(b, dict))
    return ""


def _approx_tokens(obj: Any) -> int:
    return max(1, len(json.dumps(obj)) // 4)


def _pieces(text: str, n: int = 6) -> list[str]:
    size = max(1, len(text) // n)
    return [text[i : i + size] for i in range(0, len(text), size)]


def _delay(text: str) -> float:
    return 1.0 if "please slow" in text else CHUNK_DELAY


def _auth_echo(request: Request) -> dict[str, str]:
    """Tell the caller which auth header we saw (never the value)."""
    seen = [h for h in ("authorization", "x-api-key") if h in request.headers]
    return {"x-mock-auth-seen": ",".join(seen) or "none"}


# --------------------------------------------------------------------------- Anthropic


def _anthropic_error(status: int, etype: str, msg: str) -> JSONResponse:
    return JSONResponse(
        {"type": "error", "error": {"type": etype, "message": msg}}, status_code=status
    )


@app.post("/v1/messages/count_tokens")
async def anthropic_count_tokens(request: Request):
    body = await request.json()
    return {"input_tokens": _approx_tokens(body.get("messages", []))}


@app.post("/v1/messages")
async def anthropic_messages(request: Request):
    body = await request.json()
    text = _last_user_text(body.get("messages", []))
    if "please 429" in text:
        r = _anthropic_error(429, "rate_limit_error", "mock rate limit")
        r.headers["retry-after"] = "5"
        return r
    if "please 500" in text:
        return _anthropic_error(500, "api_error", "mock internal error")

    model = body.get("model", "mock-model")
    tools = body.get("tools") or []
    msg_id = "msg_mock_" + uuid.uuid4().hex[:16]
    in_tok = _approx_tokens(body.get("messages", []))
    tool = None
    if tools:
        t = tools[0]
        tool = {"id": "toolu_mock_" + uuid.uuid4().hex[:16], "name": t.get("name", "tool"),
                "input": {"path": "README.md"}}
    reply = "Let me use a tool." if tool else REPLY_TEXT
    out_tok = max(1, len(reply) // 4) + (10 if tool else 0)
    stop = "tool_use" if tool else "end_turn"
    headers = _auth_echo(request)

    if not body.get("stream"):
        content: list[dict[str, Any]] = [{"type": "text", "text": reply}]
        if tool:
            content.append({"type": "tool_use", **tool})
        return JSONResponse(
            {
                "id": msg_id, "type": "message", "role": "assistant", "model": model,
                "content": content, "stop_reason": stop, "stop_sequence": None,
                "usage": {"input_tokens": in_tok, "cache_creation_input_tokens": 0,
                          "cache_read_input_tokens": 0, "output_tokens": out_tok},
            },
            headers=headers,
        )

    delay = _delay(text)

    def ev(name: str, data: dict[str, Any]) -> bytes:
        return f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()

    async def gen() -> AsyncIterator[bytes]:
        yield ev("message_start", {"type": "message_start", "message": {
            "id": msg_id, "type": "message", "role": "assistant", "model": model, "content": [],
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": in_tok, "cache_creation_input_tokens": 0,
                      "cache_read_input_tokens": 0, "output_tokens": 1}}})
        yield ev("content_block_start", {"type": "content_block_start", "index": 0,
                                         "content_block": {"type": "text", "text": ""}})
        yield ev("ping", {"type": "ping"})
        for p in _pieces(reply):
            await asyncio.sleep(delay)
            yield ev("content_block_delta", {"type": "content_block_delta", "index": 0,
                                             "delta": {"type": "text_delta", "text": p}})
        yield ev("content_block_stop", {"type": "content_block_stop", "index": 0})
        if tool:
            await asyncio.sleep(delay)
            yield ev("content_block_start", {"type": "content_block_start", "index": 1,
                                             "content_block": {"type": "tool_use", "id": tool["id"],
                                                               "name": tool["name"], "input": {}}})
            args = json.dumps(tool["input"])
            for p in (args[: len(args) // 2], args[len(args) // 2 :]):
                await asyncio.sleep(delay)
                yield ev("content_block_delta", {"type": "content_block_delta", "index": 1,
                                                 "delta": {"type": "input_json_delta", "partial_json": p}})
            yield ev("content_block_stop", {"type": "content_block_stop", "index": 1})
        yield ev("message_delta", {"type": "message_delta",
                                   "delta": {"stop_reason": stop, "stop_sequence": None},
                                   "usage": {"output_tokens": out_tok}})
        yield ev("message_stop", {"type": "message_stop"})

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"cache-control": "no-cache", **headers})


# --------------------------------------------------------------------------- OpenAI


def _openai_error(status: int, msg: str, code: str) -> JSONResponse:
    return JSONResponse({"error": {"message": msg, "type": "mock_error", "code": code}}, status_code=status)


@app.get("/v1/models")
async def openai_models():
    return {"object": "list", "data": [
        {"id": m, "object": "model", "created": 0, "owned_by": "mock"}
        for m in ("mock-fast", "mock-smart")
    ]}


@app.post("/v1/chat/completions")
async def openai_chat(request: Request):
    if not request.headers.get("authorization", "").startswith("Bearer "):
        return _openai_error(401, "mock: missing Bearer token", "invalid_api_key")
    body = await request.json()
    text = _last_user_text(body.get("messages", []))
    if "please 429" in text:
        r = _openai_error(429, "mock rate limit", "rate_limit_exceeded")
        r.headers["retry-after"] = "5"
        return r
    if "please 500" in text:
        return _openai_error(500, "mock internal error", "server_error")

    model = body.get("model", "mock-model")
    tools = body.get("tools") or []
    cid = "chatcmpl-mock" + uuid.uuid4().hex[:12]
    created = int(time.time())
    p_tok = _approx_tokens(body.get("messages", []))
    tool = None
    if tools:
        fn = tools[0].get("function", {})
        tool = {"id": "call_mock_" + uuid.uuid4().hex[:12], "name": fn.get("name", "tool"),
                "arguments": json.dumps({"path": "README.md"})}
    reply = "Let me use a tool." if tool else REPLY_TEXT
    c_tok = max(1, len(reply) // 4) + (10 if tool else 0)
    finish = "tool_calls" if tool else "stop"
    usage = {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok}

    if not body.get("stream"):
        message: dict[str, Any] = {"role": "assistant", "content": reply}
        if tool:
            message["tool_calls"] = [{"id": tool["id"], "type": "function",
                                      "function": {"name": tool["name"], "arguments": tool["arguments"]}}]
        return {"id": cid, "object": "chat.completion", "created": created, "model": model,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": usage}

    delay = _delay(text)

    def chunk(choices: list[dict[str, Any]], **extra: Any) -> bytes:
        d = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
             "choices": choices, **extra}
        return f"data: {json.dumps(d)}\n\n".encode()

    async def gen() -> AsyncIterator[bytes]:
        yield chunk([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
        for p in _pieces(reply):
            await asyncio.sleep(delay)
            yield chunk([{"index": 0, "delta": {"content": p}, "finish_reason": None}])
        if tool:
            await asyncio.sleep(delay)
            yield chunk([{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": tool["id"], "type": "function",
                          "function": {"name": tool["name"], "arguments": ""}}]}, "finish_reason": None}])
            a = tool["arguments"]
            for p in (a[: len(a) // 2], a[len(a) // 2 :]):
                await asyncio.sleep(delay)
                yield chunk([{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": p}}]},
                              "finish_reason": None}])
        yield chunk([{"index": 0, "delta": {}, "finish_reason": finish}])
        yield chunk([], usage=usage)  # always sent (like stream_options.include_usage=true)
        yield b"data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"cache-control": "no-cache"})


@app.get("/healthz")
async def healthz():
    return {"status": "ok", "service": "mock-upstream"}


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9999)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
