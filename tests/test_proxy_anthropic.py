from __future__ import annotations

import json

import httpx

import fixtures as fx
from conftest import build_settings
from inferno.pipeline.base import Handled, Pipeline

CLIENT_HEADERS = {
    "content-type": "application/json",
    "authorization": "Bearer sk-ant-oat01-client-oauth-token",
    "x-api-key": "sk-ant-api03-client-key",
    "anthropic-version": "2023-06-01",
    "anthropic-beta": "claude-code-20250219,oauth-2025-04-20,interleaved-thinking-2025-05-14",
    "anthropic-dangerous-direct-browser-access": "true",
    "x-app": "cli",
    "x-stainless-lang": "js",
    "user-agent": "claude-cli/2.0.0 (external, cli)",
    "accept-encoding": "gzip, deflate, br",
    "te": "trailers",
    "keep-alive": "timeout=5",
}


def assert_inferno_headers(resp: httpx.Response, provider: str, model: str) -> None:
    assert resp.headers.get("x-inferno-request-id")
    assert resp.headers.get("x-inferno-provider") == provider
    assert resp.headers.get("x-inferno-model") == model


def assert_anthropic_error(resp: httpx.Response, status: int) -> dict:
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert body["type"] == "error"
    assert isinstance(body["error"], dict)
    assert body["error"].get("type")
    assert body["error"].get("message")
    return body


# ------------------------------------------------------------------ non-stream


async def test_non_stream_byte_faithful_and_headers(client, upstream):
    upstream.on(
        "/v1/messages",
        fx.json_reply(
            fx.ANTHROPIC_MESSAGE_RESPONSE_BYTES,
            headers={"request-id": "req_011abc", "anthropic-ratelimit-requests-remaining": "49"},
        ),
    )
    body = fx.anthropic_request_bytes()
    resp = await client.post("/v1/messages?beta=true", content=body, headers=CLIENT_HEADERS)

    assert resp.status_code == 200
    assert resp.content == fx.ANTHROPIC_MESSAGE_RESPONSE_BYTES
    assert resp.json()["content"][1]["id"] == fx.ANTHROPIC_TOOL_USE_ID
    assert resp.headers["content-type"].startswith("application/json")
    assert resp.headers.get("request-id") == "req_011abc"
    assert resp.headers.get("anthropic-ratelimit-requests-remaining") == "49"
    assert_inferno_headers(resp, "anthropic", "claude-sonnet-4-5-20250929")

    assert len(upstream.requests) == 1
    up = upstream.last
    assert up.method == "POST"
    assert up.url.host == "api.anthropic.com"
    assert up.url.scheme == "https"
    assert up.path == "/v1/messages"
    assert up.url.query == b"beta=true"
    assert up.body == body  # byte-identical, no re-serialization

    h = up.headers
    # auth passthrough: both, unchanged, exactly once
    assert h.get_list("authorization") == ["Bearer sk-ant-oat01-client-oauth-token"]
    assert h.get_list("x-api-key") == ["sk-ant-api03-client-key"]
    assert h["anthropic-version"] == "2023-06-01"
    assert h["anthropic-beta"] == CLIENT_HEADERS["anthropic-beta"]
    assert h["anthropic-dangerous-direct-browser-access"] == "true"
    assert h["x-app"] == "cli"
    assert h["x-stainless-lang"] == "js"
    # not copied blindly
    assert h["host"] == "api.anthropic.com"
    assert int(h["content-length"]) == len(body)
    assert h.get("accept-encoding") == "identity"
    assert "te" not in h
    assert "keep-alive" not in h


async def test_non_stream_anthropic_prefix_alias(client, upstream):
    upstream.on("/v1/messages", fx.json_reply(fx.ANTHROPIC_MESSAGE_RESPONSE_BYTES))
    body = fx.anthropic_request_bytes()
    resp = await client.post("/anthropic/v1/messages", content=body, headers=CLIENT_HEADERS)
    assert resp.status_code == 200
    assert resp.content == fx.ANTHROPIC_MESSAGE_RESPONSE_BYTES
    assert upstream.last.url.host == "api.anthropic.com"
    assert upstream.last.path == "/v1/messages"
    assert upstream.last.body == body


async def test_virtual_model_rewrites_only_model(client, upstream):
    upstream.on("/v1/messages", fx.json_reply(fx.ANTHROPIC_MESSAGE_RESPONSE_BYTES))
    body = fx.anthropic_request_bytes(model="inferno/smart")
    resp = await client.post("/v1/messages", content=body, headers=CLIENT_HEADERS)
    assert resp.status_code == 200
    assert_inferno_headers(resp, "anthropic", "claude-opus-4-1-20250805")

    original = json.loads(body)
    original["model"] = "claude-opus-4-1-20250805"
    expected = json.dumps(original, ensure_ascii=False, separators=(",", ":")).encode()
    up = upstream.last
    assert up.body == expected
    assert list(json.loads(up.body)) == list(json.loads(body))  # key order preserved
    assert int(up.headers["content-length"]) == len(up.body)  # not the client's length


async def test_unparseable_body_forwarded_verbatim(client, upstream):
    upstream.on("/v1/messages", fx.json_reply(b'{"type":"error","error":{"type":"invalid_request_error","message":"bad json"}}', status=400))
    body = b'{"model": "claude-sonnet-4-5", "messages": [  <- not json'
    resp = await client.post("/v1/messages", content=body, headers=CLIENT_HEADERS)
    # Either forwarded (upstream decides) or rejected locally; never a 5xx crash.
    assert resp.status_code == 400
    if upstream.requests:
        assert upstream.last.body == body


# ------------------------------------------------------------------ streaming


async def test_stream_bytes_identical(client, upstream):
    upstream.on("/v1/messages", fx.sse_reply(fx.ANTHROPIC_SSE_CHUNKS))
    body = fx.anthropic_request_bytes(stream=True)
    async with client.stream("POST", "/v1/messages", content=body, headers=CLIENT_HEADERS) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert_inferno_headers(resp, "anthropic", "claude-sonnet-4-5-20250929")
        received = b"".join([c async for c in resp.aiter_raw()])
    assert received == fx.ANTHROPIC_SSE_BYTES
    assert b"".join(fx.ANTHROPIC_SSE_CHUNKS) == received
    assert upstream.last.body == body
    assert upstream.last.headers.get("accept-encoding") == "identity"


async def test_stream_upstream_error_status_returned(client, upstream):
    upstream.on(
        "/v1/messages",
        fx.json_reply(fx.ANTHROPIC_RATE_LIMIT_BODY, status=429, headers={"retry-after": "17"}),
    )
    body = fx.anthropic_request_bytes(stream=True)
    resp = await client.post("/v1/messages", content=body, headers=CLIENT_HEADERS)
    assert resp.status_code == 429
    assert resp.content == fx.ANTHROPIC_RATE_LIMIT_BODY
    assert resp.headers.get("retry-after") == "17"


# ------------------------------------------------------------------ other endpoints


async def test_count_tokens_forwarded(client, upstream):
    upstream.on("/v1/messages/count_tokens", fx.json_reply(fx.ANTHROPIC_COUNT_TOKENS_RESPONSE))
    body = json.dumps({"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "hi"}]}).encode()
    resp = await client.post("/v1/messages/count_tokens", content=body, headers=CLIENT_HEADERS)
    assert resp.status_code == 200
    assert resp.content == fx.ANTHROPIC_COUNT_TOKENS_RESPONSE
    assert upstream.last.path == "/v1/messages/count_tokens"
    assert upstream.last.body == body
    assert upstream.last.headers["x-api-key"] == CLIENT_HEADERS["x-api-key"]


async def test_count_tokens_prefix_alias(client, upstream):
    upstream.on("/v1/messages/count_tokens", fx.json_reply(fx.ANTHROPIC_COUNT_TOKENS_RESPONSE))
    body = b'{"model":"claude-sonnet-4-5","messages":[]}'
    resp = await client.post("/anthropic/v1/messages/count_tokens", content=body, headers=CLIENT_HEADERS)
    assert resp.status_code == 200
    assert upstream.last.path == "/v1/messages/count_tokens"


async def test_unknown_v1_path_forwarded_post(client, upstream):
    upstream.default = fx.json_reply(b'{"ok":true,"from":"upstream"}', status=201)
    body = b'{"anything": [1, 2]}'
    resp = await client.post("/v1/some/other?x=1&y=two", content=body, headers=CLIENT_HEADERS)
    assert resp.status_code == 201
    assert resp.content == b'{"ok":true,"from":"upstream"}'
    up = upstream.last
    assert up.method == "POST"
    assert up.url.host == "api.anthropic.com"
    assert up.path == "/v1/some/other"
    assert up.url.query == b"x=1&y=two"
    assert up.body == body
    assert up.headers["authorization"] == CLIENT_HEADERS["authorization"]


async def test_unknown_v1_path_forwarded_get(client, upstream):
    upstream.default = fx.json_reply({"data": [{"id": "claude-sonnet-4-5"}]})
    resp = await client.get("/v1/models", headers=CLIENT_HEADERS)
    assert resp.status_code == 200
    assert resp.json()["data"][0]["id"] == "claude-sonnet-4-5"
    assert upstream.last.method == "GET"
    assert upstream.last.path == "/v1/models"


# ------------------------------------------------------------------ errors


async def test_upstream_429_returned_unchanged(client, upstream):
    upstream.on(
        "/v1/messages",
        fx.json_reply(fx.ANTHROPIC_RATE_LIMIT_BODY, status=429, headers={"retry-after": "30"}),
    )
    resp = await client.post("/v1/messages", content=fx.anthropic_request_bytes(), headers=CLIENT_HEADERS)
    assert resp.status_code == 429
    assert resp.content == fx.ANTHROPIC_RATE_LIMIT_BODY
    assert resp.headers["content-type"].startswith("application/json")
    assert resp.headers.get("retry-after") == "30"


async def test_upstream_500_non_json_returned_unchanged(client, upstream):
    def reply(_req):
        return httpx.Response(529, headers={"content-type": "text/html"}, content=b"<html>overloaded</html>")

    upstream.on("/v1/messages", reply)
    resp = await client.post("/v1/messages", content=fx.anthropic_request_bytes(), headers=CLIENT_HEADERS)
    assert resp.status_code == 529
    assert resp.content == b"<html>overloaded</html>"
    assert resp.headers["content-type"].startswith("text/html")


async def test_connect_error_502(client, upstream):
    upstream.on("/v1/messages", fx.raise_reply(fx.connect_error))
    resp = await client.post("/v1/messages", content=fx.anthropic_request_bytes(), headers=CLIENT_HEADERS)
    assert_anthropic_error(resp, 502)
    assert resp.headers.get("x-inferno-request-id")


async def test_timeout_504(client, upstream):
    upstream.on("/v1/messages", fx.raise_reply(fx.read_timeout))
    resp = await client.post("/v1/messages", content=fx.anthropic_request_bytes(), headers=CLIENT_HEADERS)
    assert_anthropic_error(resp, 504)


async def test_stream_connect_error_502(client, upstream):
    upstream.on("/v1/messages", fx.raise_reply(fx.connect_error))
    resp = await client.post(
        "/v1/messages", content=fx.anthropic_request_bytes(stream=True), headers=CLIENT_HEADERS
    )
    assert_anthropic_error(resp, 502)


async def test_cross_protocol_400(client, upstream):
    body = fx.anthropic_request_bytes(model="auto")  # auto -> groq (openai protocol)
    resp = await client.post("/v1/messages", content=body, headers=CLIENT_HEADERS)
    body = assert_anthropic_error(resp, 400)
    assert "cross-protocol" in body["error"]["message"]
    assert upstream.requests == []


# ------------------------------------------------------------------ pipeline extension point


async def test_pipeline_handled_short_circuits(make_app, upstream):
    class Answer:
        name = "answer"

        async def process(self, ctx):
            return Handled(status_code=200, body=b'{"handled":true}', headers={"content-type": "application/json"})

    app = make_app(build_settings(), pipeline=Pipeline([Answer()]))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://inferno") as c:
        resp = await c.post("/v1/messages", content=fx.anthropic_request_bytes(), headers=CLIENT_HEADERS)
    assert resp.status_code == 200
    assert resp.content == b'{"handled":true}'
    assert upstream.requests == []


async def test_pipeline_stage_sees_target_and_original_body(make_app, upstream):
    seen = {}

    class Spy:
        name = "spy"

        async def process(self, ctx):
            seen["provider"] = ctx.target.provider
            seen["model"] = ctx.target.model
            seen["body"] = ctx.request.body
            return None

    upstream.on("/v1/messages", fx.json_reply(fx.ANTHROPIC_MESSAGE_RESPONSE_BYTES))
    app = make_app(build_settings(), pipeline=Pipeline([Spy()]))
    body = fx.anthropic_request_bytes()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://inferno") as c:
        resp = await c.post("/v1/messages", content=body, headers=CLIENT_HEADERS)
    assert resp.status_code == 200
    assert seen == {"provider": "anthropic", "model": "claude-sonnet-4-5-20250929", "body": body}


async def test_repeated_request_headers_not_collapsed(client, upstream):
    # Some clients send anthropic-beta as several header lines instead of one comma-joined value.
    upstream.on("/v1/messages", fx.json_reply(fx.ANTHROPIC_MESSAGE_RESPONSE_BYTES))
    headers = [
        ("content-type", "application/json"),
        ("x-api-key", "sk-ant-api03-client-key"),
        ("anthropic-version", "2023-06-01"),
        ("anthropic-beta", "prompt-caching-2024-07-31"),
        ("anthropic-beta", "interleaved-thinking-2025-05-14"),
    ]
    resp = await client.post("/v1/messages", content=fx.anthropic_request_bytes(), headers=headers)
    assert resp.status_code == 200
    values = ",".join(upstream.last.headers.get_list("anthropic-beta"))
    assert "prompt-caching-2024-07-31" in values
    assert "interleaved-thinking-2025-05-14" in values
