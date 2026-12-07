from __future__ import annotations

import json
import logging

import httpx
import pytest

import fixtures as fx
from conftest import build_settings, wait_for
from inferno.observability.logs import redact_headers

ANTH_HEADERS = {
    "content-type": "application/json",
    "x-api-key": "sk-ant-api03-client-key",
    "anthropic-version": "2023-06-01",
}


def _as_dict(r):
    return r if isinstance(r, dict) else r.model_dump()


def _records(data):
    """/stats/recent may return a bare list or wrap it in an object."""
    if isinstance(data, list):
        return data
    for key in ("records", "recent", "items", "data", "requests"):
        if isinstance(data.get(key), list):
            return data[key]
    raise AssertionError(f"unrecognized /stats/recent shape: {data!r}")


async def _do_one_of_each(client, upstream):
    upstream.on("/v1/messages", fx.json_reply(fx.ANTHROPIC_MESSAGE_RESPONSE_BYTES))
    r1 = await client.post("/v1/messages", content=fx.anthropic_request_bytes(), headers=ANTH_HEADERS)
    assert r1.status_code == 200

    upstream.on("/v1/messages", fx.sse_reply(fx.ANTHROPIC_SSE_CHUNKS))
    async with client.stream(
        "POST", "/v1/messages", content=fx.anthropic_request_bytes(stream=True), headers=ANTH_HEADERS
    ) as r2:
        assert r2.status_code == 200
        await r2.aread()
    return r1, r2


async def test_stats_after_stream_and_non_stream(app, client, upstream):
    await _do_one_of_each(client, upstream)
    rec = app.state.recorder
    assert await wait_for(lambda: rec.stats()["total_requests"] == 2), rec.stats()

    s = rec.stats()
    assert s["errors"] == 0
    assert s["error_rate"] == 0
    tok = s["tokens"]
    assert tok["input"] == 2095 + 472
    assert tok["output"] == 503 + 89
    assert tok["cache_creation"] == 512 + 1024
    assert tok["cache_read"] == 18000 + 20480  # incl. cache_read from SSE message_start
    lat = s["latency_ms"]
    assert lat["max"] is not None and lat["max"] >= lat["p95"] >= lat["p50"] >= 0
    assert "anthropic" in s["by_provider"]
    assert any("claude-sonnet-4-5-20250929" in k for k in s["by_model"])
    assert "estimated_cost_usd" in s


async def test_recent_records_metadata(app, client, upstream):
    r1, r2 = await _do_one_of_each(client, upstream)
    rec = app.state.recorder
    assert await wait_for(lambda: len(rec.recent(10)) == 2)
    recent = [_as_dict(r) for r in rec.recent(10)]
    by_id = {r["request_id"]: r for r in recent}
    nonstream = by_id[r1.headers["x-inferno-request-id"]]
    stream = by_id[r2.headers["x-inferno-request-id"]]

    assert nonstream["stream"] is False and stream["stream"] is True
    assert nonstream["status_code"] == 200 and stream["status_code"] == 200
    assert nonstream["provider"] == "anthropic"
    assert nonstream["upstream_model"] == "claude-sonnet-4-5-20250929"
    assert nonstream["stop_reason"] == "tool_use" and stream["stop_reason"] == "tool_use"
    assert stream["usage"]["cache_read_input_tokens"] == 20480
    assert stream["usage"]["output_tokens"] == 89
    assert nonstream["message_count"] == 3
    assert nonstream["tool_names"] == ["Read", "Bash"]
    assert nonstream["request_bytes"] == len(fx.anthropic_request_bytes())
    assert nonstream["response_bytes"] == len(fx.ANTHROPIC_MESSAGE_RESPONSE_BYTES)
    assert stream["response_bytes"] == len(fx.ANTHROPIC_SSE_BYTES)
    assert stream["ttfb_ms"] is not None and stream["latency_ms"] >= stream["ttfb_ms"]
    # no conversation content in records
    dumped = json.dumps(recent, ensure_ascii=False)
    assert "résumé" not in dumped and "Let me look" not in dumped


async def test_errors_counted_for_429(app, client, upstream):
    upstream.on("/v1/messages", fx.json_reply(fx.ANTHROPIC_MESSAGE_RESPONSE_BYTES))
    await client.post("/v1/messages", content=fx.anthropic_request_bytes(), headers=ANTH_HEADERS)
    upstream.on("/v1/messages", fx.json_reply(fx.ANTHROPIC_RATE_LIMIT_BODY, status=429))
    r = await client.post("/v1/messages", content=fx.anthropic_request_bytes(), headers=ANTH_HEADERS)
    assert r.status_code == 429

    rec = app.state.recorder
    assert await wait_for(lambda: rec.stats()["total_requests"] == 2)
    s = rec.stats()
    assert s["errors"] == 1
    assert s["error_rate"] == pytest.approx(0.5)
    err = [r for r in map(_as_dict, rec.recent(10)) if r["status_code"] == 429]
    assert len(err) == 1 and err[0]["error_type"]
    assert "429" in err[0]["error_type"]


async def test_connect_error_recorded(app, client, upstream):
    upstream.on("/v1/messages", fx.raise_reply(fx.connect_error))
    r = await client.post("/v1/messages", content=fx.anthropic_request_bytes(), headers=ANTH_HEADERS)
    assert r.status_code == 502
    rec = app.state.recorder
    assert await wait_for(lambda: rec.stats()["total_requests"] == 1)
    assert rec.stats()["errors"] == 1


async def test_stats_endpoints(client, upstream):
    await _do_one_of_each(client, upstream)

    async def total():
        return (await client.get("/stats")).json()["total_requests"]

    for _ in range(200):
        if await total() == 2:
            break
    r = await client.get("/stats")
    assert r.status_code == 200
    s = r.json()
    assert s["total_requests"] == 2
    assert s["tokens"]["cache_read"] == 38480

    r = await client.get("/stats/recent", params={"limit": 1})
    assert r.status_code == 200
    recs = _records(r.json())
    assert len(recs) == 1
    assert recs[0]["request_id"].startswith("inf_")
    assert "résumé" not in r.text

    r = await client.get("/stats/recent")
    assert len(_records(r.json())) == 2


async def test_healthz(client):
    r = await client.get("/healthz")
    assert r.status_code == 200
    assert "ok" in r.text.lower()


async def test_stats_endpoints_not_recorded(app, client):
    await client.get("/healthz")
    await client.get("/stats")
    assert app.state.recorder.stats()["total_requests"] == 0


# ------------------------------------------------------------------ redaction


def test_redact_headers():
    src = {
        "authorization": "Bearer sk-SECRET",
        "x-api-key": "sk-ant-SECRET",
        "x-goog-api-key": "AIzaSECRET",
        "api-key": "azureSECRET",
        "cookie": "session=SECRET",
        "proxy-authorization": "Basic SECRET",
        "x-custom-token": "tokSECRET",
        "x-client-secret": "SECRET",
        "anthropic-version": "2023-06-01",
        "anthropic-beta": "prompt-caching-2024-07-31",
        "content-type": "application/json",
        "user-agent": "claude-cli/2.0",
    }
    out = redact_headers(src)
    low = {k.lower(): v for k, v in out.items()}
    for k in ("authorization", "x-api-key", "x-goog-api-key", "api-key", "cookie",
              "proxy-authorization", "x-custom-token", "x-client-secret"):
        assert low[k] == "[REDACTED]", k
    assert low["anthropic-version"] == "2023-06-01"
    assert low["anthropic-beta"] == "prompt-caching-2024-07-31"
    assert low["content-type"] == "application/json"
    assert low["user-agent"] == "claude-cli/2.0"
    assert "SECRET" not in json.dumps(out)
    assert src["authorization"] == "Bearer sk-SECRET"  # input not mutated


def test_redact_headers_case_insensitive_and_httpx_headers():
    out = redact_headers({"Authorization": "Bearer sk-SECRET", "X-Api-Key": "k-SECRET", "Anthropic-Version": "v"})
    assert "SECRET" not in json.dumps(out)
    assert "v" in out.values()
    out2 = redact_headers(httpx.Headers({"Authorization": "Bearer sk-SECRET", "Accept": "*/*"}))
    assert "SECRET" not in json.dumps(dict(out2))


# ------------------------------------------------------------------ persistence


async def test_capture_off_writes_nothing(make_app, upstream, tmp_path):
    cap = tmp_path / "captures"
    s = build_settings(observability={"capture_bodies": False, "capture_dir": str(cap), "jsonl_path": None})
    app = make_app(s)
    upstream.on("/v1/messages", fx.json_reply(fx.ANTHROPIC_MESSAGE_RESPONSE_BYTES))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://inferno") as c:
        r = await c.post("/v1/messages", content=fx.anthropic_request_bytes(), headers=ANTH_HEADERS)
    assert r.status_code == 200
    assert not cap.exists() or not any(cap.iterdir())
    assert list(tmp_path.rglob("*")) == ([cap] if cap.exists() else [])


async def test_jsonl_metadata_only(make_app, upstream, tmp_path):
    path = tmp_path / "sub" / "requests.jsonl"
    s = build_settings(observability={"jsonl_path": str(path)})
    app = make_app(s)
    upstream.on("/v1/messages", fx.json_reply(fx.ANTHROPIC_MESSAGE_RESPONSE_BYTES))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://inferno") as c:
        r = await c.post("/v1/messages", content=fx.anthropic_request_bytes(), headers=ANTH_HEADERS)
    assert r.status_code == 200
    assert await wait_for(lambda: path.exists() and path.read_text().strip() != "")
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["request_id"] == r.headers["x-inferno-request-id"]
    text = path.read_text()
    assert "résumé" not in text and "Let me look" not in text and "café" not in text
    assert "sk-ant-api03-client-key" not in text


# ------------------------------------------------------------------ secrets never logged


async def test_secrets_never_logged(make_app, upstream, monkeypatch, caplog, capsys):
    env_secret = "sk-ENVSECRET456"
    monkeypatch.setenv("TEST_GROQ_KEY", env_secret)
    caplog.set_level(logging.DEBUG)
    s = build_settings(observability={"log_level": "DEBUG", "log_format": "json"})
    app = make_app(s)
    caplog.set_level(logging.DEBUG)  # in case create_app reset levels

    upstream.on("/v1/messages", fx.json_reply(fx.ANTHROPIC_MESSAGE_RESPONSE_BYTES))
    upstream.on("/chat/completions", fx.json_reply(fx.OPENAI_CHAT_RESPONSE_BYTES))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://inferno") as c:
        await c.post(
            "/v1/messages",
            content=fx.anthropic_request_bytes(),
            headers={"authorization": "Bearer sk-SECRET123", "x-api-key": "sk-ant-XSECRET789",
                     "anthropic-version": "2023-06-01", "content-type": "application/json"},
        )
        await c.post(
            "/openai/v1/chat/completions",
            content=fx.openai_request_bytes(),
            headers={"authorization": "Bearer sk-SECRET123", "content-type": "application/json"},
        )
        upstream.on("/v1/messages", fx.raise_reply(fx.connect_error))
        await c.post(
            "/v1/messages",
            content=fx.anthropic_request_bytes(),
            headers={"authorization": "Bearer sk-SECRET123", "content-type": "application/json"},
        )
    assert len(upstream.requests) == 3
    assert upstream.requests[1].headers["authorization"] == f"Bearer {env_secret}"

    captured = capsys.readouterr()
    log_text = "\n".join(
        [caplog.text, captured.out, captured.err]
        + [r.getMessage() for r in caplog.records]
        + [repr(r.__dict__) for r in caplog.records]
    )
    for secret in ("sk-SECRET123", "sk-ant-XSECRET789", env_secret):
        assert secret not in log_text, f"{secret} leaked into logs"
    recent = json.dumps([_as_dict(r) for r in app.state.recorder.recent(10)])
    for secret in ("sk-SECRET123", "sk-ant-XSECRET789", env_secret):
        assert secret not in recent


# ------------------------------------------------------------------ stream failure modes


async def test_in_stream_error_event_recorded_as_error(app, client, upstream):
    # HTTP 200 SSE whose body carries `event: error` (e.g. overloaded mid-stream): the tap's
    # error_type must reach the record, otherwise such failures are invisible in /stats.
    chunks = fx.ANTHROPIC_SSE_EVENTS[:4] + [fx.ANTHROPIC_SSE_ERROR_EVENT]
    upstream.on("/v1/messages", fx.sse_reply(chunks))
    r = await client.post("/v1/messages", content=fx.anthropic_request_bytes(stream=True), headers=ANTH_HEADERS)
    assert r.status_code == 200
    assert r.content == b"".join(chunks)  # relayed unchanged
    rec = app.state.recorder
    assert await wait_for(lambda: rec.stats()["total_requests"] == 1)
    record = _as_dict(rec.recent(1)[0])
    assert record["error_type"] and "overloaded" in record["error_type"], record
    assert rec.stats()["errors"] == 1


async def test_mid_stream_upstream_failure_recorded(app, client, upstream):
    async def broken():
        yield fx.ANTHROPIC_SSE_EVENTS[0]
        yield fx.ANTHROPIC_SSE_EVENTS[1]
        raise httpx.ReadError("connection reset by peer")

    upstream.on(
        "/v1/messages",
        lambda _r: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=broken()),
    )
    try:
        r = await client.post(
            "/v1/messages", content=fx.anthropic_request_bytes(stream=True), headers=ANTH_HEADERS
        )
        assert r.status_code == 200
        assert r.content.startswith(fx.ANTHROPIC_SSE_EVENTS[0])
    except httpx.HTTPError:
        pass  # aborting the client response is also acceptable
    rec = app.state.recorder
    assert await wait_for(lambda: rec.stats()["total_requests"] == 1)
    record = _as_dict(rec.recent(1)[0])
    assert record["error_type"], record
    assert record["usage"]["input_tokens"] == 472  # usage seen before the failure is kept
