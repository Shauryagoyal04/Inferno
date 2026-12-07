"""Side-call routing stage (off by default) and benchmark run labels."""

from __future__ import annotations

import httpx
import pytest

from conftest import build_settings, wait_for
from fixtures import json_reply

CHAT_OK = {"choices": [{"index": 0, "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Title"}}],
           "usage": {"prompt_tokens": 5, "completion_tokens": 1}}
TOOLS = [{"type": "function", "function": {"name": "bash", "parameters": {}}}]


def settings_with(stages: list[str]):
    return build_settings(
        providers=[
            {"name": "gemini", "protocol": "openai", "auth": "inject", "api_key_env": "TEST_GEMINI_KEY",
             "base_url": "https://generativelanguage.googleapis.com/v1beta/openai"},
            {"name": "groq", "protocol": "openai", "auth": "inject", "api_key_env": "TEST_GROQ_KEY",
             "base_url": "https://api.groq.com/openai/v1"},
        ],
        virtual_models={
            "auto": {"provider": "gemini", "model": "gemini-3-flash-preview"},
            "fast": {"provider": "groq", "model": "openai/gpt-oss-120b"},
            "smart": {"provider": "gemini", "model": "gemini-2.5-pro"},
        },
        defaults={"anthropic": None, "openai": "gemini"},
        pipeline={"stages": stages},
    )


async def _client(make_app, monkeypatch, stages):
    monkeypatch.setenv("TEST_GEMINI_KEY", "g")
    monkeypatch.setenv("TEST_GROQ_KEY", "q")
    app = make_app(settings_with(stages))
    return app, httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://inferno")


async def test_side_call_routed_to_fast_when_enabled(make_app, monkeypatch, upstream):
    upstream.default = json_reply(CHAT_OK)
    app, c = await _client(make_app, monkeypatch, ["side_call_router"])
    async with c:
        r = await c.post("/openai/v1/chat/completions",
                         json={"model": "auto", "messages": [{"role": "user", "content": "title?"}]})
    assert r.status_code == 200
    assert upstream.last.url.host == "api.groq.com"
    assert upstream.last.json()["model"] == "openai/gpt-oss-120b"
    assert r.headers["x-inferno-provider"] == "groq"
    rec = app.state.recorder.recent(1)[0]
    assert rec["routed_by"] == "side_call_router"
    assert rec["virtual_model"] == "auto"


async def test_tool_calls_stay_on_main_model(make_app, monkeypatch, upstream):
    upstream.default = json_reply(CHAT_OK)
    app, c = await _client(make_app, monkeypatch, ["side_call_router"])
    async with c:
        await c.post("/openai/v1/chat/completions",
                     json={"model": "auto", "tools": TOOLS,
                           "messages": [{"role": "user", "content": "do work"}]})
    assert upstream.last.url.host == "generativelanguage.googleapis.com"
    assert app.state.recorder.recent(1)[0]["routed_by"] is None


async def test_explicit_model_not_rerouted(make_app, monkeypatch, upstream):
    upstream.default = json_reply(CHAT_OK)
    app, c = await _client(make_app, monkeypatch, ["side_call_router"])
    async with c:
        await c.post("/openai/v1/chat/completions",
                     json={"model": "gemini/gemini-2.5-flash",
                           "messages": [{"role": "user", "content": "x"}]})
    assert upstream.last.url.host == "generativelanguage.googleapis.com"


async def test_disabled_by_default_is_pass_through(make_app, monkeypatch, upstream):
    upstream.default = json_reply(CHAT_OK)
    app, c = await _client(make_app, monkeypatch, [])
    async with c:
        await c.post("/openai/v1/chat/completions",
                     json={"model": "auto", "messages": [{"role": "user", "content": "title?"}]})
    assert upstream.last.url.host == "generativelanguage.googleapis.com"


def test_unknown_stage_rejected(make_app, monkeypatch):
    with pytest.raises(ValueError):
        make_app(settings_with(["does_not_exist"]))


async def test_bench_label_stamps_records(make_app, monkeypatch, upstream):
    upstream.default = json_reply(CHAT_OK)
    app, c = await _client(make_app, monkeypatch, [])
    async with c:
        assert (await c.post("/bench/label", json={"label": "baseline/T1"})).json() == {
            "label": "baseline/T1"}
        await c.post("/openai/v1/chat/completions",
                     json={"model": "auto", "messages": [{"role": "user", "content": "x"}]})
        await c.post("/bench/label", json={"label": None})
        await c.post("/openai/v1/chat/completions",
                     json={"model": "auto", "messages": [{"role": "user", "content": "y"}]})
        assert (await c.get("/bench/label")).json() == {"label": None}
    recs = app.state.recorder.recent(2)
    assert await wait_for(lambda: len(app.state.recorder.recent(2)) == 2)
    assert [r["label"] for r in recs] == [None, "baseline/T1"]
