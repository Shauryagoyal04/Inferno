from __future__ import annotations

import json

import fixtures as fx
from conftest import GROQ_KEY, build_settings

import httpx

CLIENT_HEADERS = {
    "content-type": "application/json",
    "authorization": "Bearer client-own-key-should-not-leak",
    "x-api-key": "client-x-api-key-should-not-leak",
    "user-agent": "opencode/0.5 ai-sdk/openai-compatible",
    "x-stainless-arch": "x64",
}

CHAT = "/openai/v1/chat/completions"


def assert_openai_error(resp: httpx.Response, status: int) -> dict:
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert isinstance(body.get("error"), dict)
    assert body["error"].get("message")
    assert "type" not in body or body.get("type") != "error"  # not the anthropic shape
    return body


async def test_virtual_model_rewrites_only_model(client, upstream, groq_key):
    upstream.on("/chat/completions", fx.json_reply(fx.OPENAI_CHAT_RESPONSE_BYTES))
    body = fx.openai_request_bytes(model="auto")
    resp = await client.post(CHAT, content=body, headers=CLIENT_HEADERS)

    assert resp.status_code == 200
    assert resp.content == fx.OPENAI_CHAT_RESPONSE_BYTES
    assert resp.json()["choices"][0]["message"]["tool_calls"][0]["id"] == "call_FthC9qRpsL5kBpwwyw6c7j4k"
    assert resp.headers.get("x-inferno-request-id")
    assert resp.headers.get("x-inferno-provider") == "groq"
    assert resp.headers.get("x-inferno-model") == "llama-3.3-70b-versatile"

    up = upstream.last
    assert up.method == "POST"
    assert str(up.url) == "https://api.groq.com/openai/v1/chat/completions"

    sent = json.loads(up.body)
    orig = json.loads(body)
    assert sent["model"] == "llama-3.3-70b-versatile"
    assert {k: v for k, v in sent.items() if k != "model"} == {k: v for k, v in orig.items() if k != "model"}
    assert list(sent) == list(orig)  # key order preserved
    # SPEC-mandated serialization for the one allowed rewrite
    orig["model"] = "llama-3.3-70b-versatile"
    assert up.body == json.dumps(orig, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert int(up.headers["content-length"]) == len(up.body)


async def test_bearer_injected_client_auth_dropped(client, upstream, groq_key):
    upstream.on("/chat/completions", fx.json_reply(fx.OPENAI_CHAT_RESPONSE_BYTES))
    await client.post(CHAT, content=fx.openai_request_bytes(), headers=CLIENT_HEADERS)
    h = upstream.last.headers
    assert h.get_list("authorization") == [f"Bearer {GROQ_KEY}"]
    assert "x-api-key" not in h
    assert "client-own-key-should-not-leak" not in str(h.raw)
    assert h["x-stainless-arch"] == "x64"  # other x-* headers pass through
    assert h["host"] == "api.groq.com"
    assert h.get("accept-encoding") == "identity"


async def test_missing_env_key_401(client, upstream, monkeypatch):
    monkeypatch.delenv("TEST_GROQ_KEY", raising=False)
    resp = await client.post(CHAT, content=fx.openai_request_bytes(), headers=CLIENT_HEADERS)
    body = assert_openai_error(resp, 401)
    assert "TEST_GROQ_KEY" in body["error"]["message"]
    assert upstream.requests == []


async def test_provider_alias(client, upstream, groq_key):
    upstream.on("/chat/completions", fx.json_reply(fx.OPENAI_CHAT_RESPONSE_BYTES))
    resp = await client.post(CHAT, content=fx.openai_request_bytes(model="groq/some-model"), headers=CLIENT_HEADERS)
    assert resp.status_code == 200
    assert resp.headers.get("x-inferno-model") == "some-model"
    assert json.loads(upstream.last.body)["model"] == "some-model"


async def test_provider_alias_with_slashes(client, upstream, groq_key):
    upstream.on("/chat/completions", fx.json_reply(fx.OPENAI_CHAT_RESPONSE_BYTES))
    resp = await client.post(
        CHAT, content=fx.openai_request_bytes(model="groq/meta-llama/llama-4-scout:free"), headers=CLIENT_HEADERS
    )
    assert resp.status_code == 200
    assert json.loads(upstream.last.body)["model"] == "meta-llama/llama-4-scout:free"


async def test_default_provider_no_rewrite_byte_identical(client, upstream, groq_key):
    upstream.on("/chat/completions", fx.json_reply(fx.OPENAI_CHAT_RESPONSE_BYTES))
    body = fx.openai_request_bytes(model="openai/gpt-oss-120b")  # unknown prefix -> default, unchanged
    resp = await client.post(CHAT, content=body, headers=CLIENT_HEADERS)
    assert resp.status_code == 200
    assert resp.headers.get("x-inferno-provider") == "groq"
    assert upstream.last.body == body


async def test_streaming_bytes_identical(client, upstream, groq_key):
    upstream.on("/chat/completions", fx.sse_reply(fx.OPENAI_SSE_CHUNKS))
    body = fx.openai_request_bytes(model="fast", stream=True)
    async with client.stream("POST", CHAT, content=body, headers=CLIENT_HEADERS) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers.get("x-inferno-model") == "llama-3.1-8b-instant"
        received = b"".join([c async for c in resp.aiter_raw()])
    assert received == fx.OPENAI_SSE_BYTES
    assert received.endswith(b"data: [DONE]\n\n")
    sent = json.loads(upstream.last.body)
    assert sent["model"] == "llama-3.1-8b-instant"
    assert "stream_options" not in sent  # body must not be augmented


async def test_upstream_429_returned_unchanged(client, upstream, groq_key):
    upstream.on("/chat/completions", fx.json_reply(fx.OPENAI_RATE_LIMIT_BODY, status=429, headers={"retry-after": "3"}))
    resp = await client.post(CHAT, content=fx.openai_request_bytes(), headers=CLIENT_HEADERS)
    assert resp.status_code == 429
    assert resp.content == fx.OPENAI_RATE_LIMIT_BODY
    assert resp.headers.get("retry-after") == "3"


async def test_connect_error_502_openai_format(client, upstream, groq_key):
    upstream.on("/chat/completions", fx.raise_reply(fx.connect_error))
    resp = await client.post(CHAT, content=fx.openai_request_bytes(), headers=CLIENT_HEADERS)
    assert_openai_error(resp, 502)


async def test_timeout_504_openai_format(client, upstream, groq_key):
    upstream.on("/chat/completions", fx.raise_reply(fx.read_timeout))
    resp = await client.post(CHAT, content=fx.openai_request_bytes(stream=True), headers=CLIENT_HEADERS)
    assert_openai_error(resp, 504)


async def test_models_lists_virtual_models(client, upstream):
    resp = await client.get("/openai/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "list"
    ids = [m["id"] for m in data["data"]]
    assert "auto" in ids and "fast" in ids
    assert all(m.get("object") == "model" for m in data["data"])
    assert upstream.requests == []


async def test_cross_protocol_400(client, upstream, groq_key):
    resp = await client.post(
        CHAT, content=fx.openai_request_bytes(model="anthropic/claude-sonnet-4-5"), headers=CLIENT_HEADERS
    )
    body = assert_openai_error(resp, 400)
    assert "cross-protocol" in body["error"]["message"]
    assert upstream.requests == []


async def test_cross_protocol_virtual_model_400(client, upstream, groq_key):
    resp = await client.post(CHAT, content=fx.openai_request_bytes(model="smart"), headers=CLIENT_HEADERS)
    assert_openai_error(resp, 400)
    assert upstream.requests == []


async def test_local_token_enforced_for_inject(make_app, upstream, groq_key):
    upstream.on("/chat/completions", fx.json_reply(fx.OPENAI_CHAT_RESPONSE_BYTES))
    app = make_app(build_settings(server={"local_token": "local-s3cret"}))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://inferno") as c:
        bad = await c.post(CHAT, content=fx.openai_request_bytes(), headers=CLIENT_HEADERS)
        assert_openai_error(bad, 401)
        assert upstream.requests == []

        ok = await c.post(
            CHAT,
            content=fx.openai_request_bytes(),
            headers={"content-type": "application/json", "authorization": "Bearer local-s3cret"},
        )
        assert ok.status_code == 200
        # the local token is never forwarded; the provider key is injected instead
        assert upstream.last.headers["authorization"] == f"Bearer {GROQ_KEY}"
