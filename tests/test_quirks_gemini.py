"""Gemini thought-signature quirk: reproduces the OpenCode -> Gemini 3 multi-turn tool failure.

Gemini returns `extra_content.google.thought_signature` on tool calls; OpenAI clients drop it;
Gemini then rejects the next turn with 400. Inferno must re-attach it.
"""

from __future__ import annotations

import json

import httpx
import pytest

from conftest import build_settings
from fixtures import json_reply, sse_reply
from inferno.providers.quirks import (
    SKIP_SIGNATURE,
    GeminiThoughtSignatures,
    build_quirks,
)
from inferno.config import ProviderConfig

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
SIG = "CvcQAdHtim-SIGNATURE-abc=="


def gemini_settings():
    return build_settings(
        providers=[
            {
                "name": "gemini",
                "protocol": "openai",
                "base_url": GEMINI_URL,
                "auth": "inject",
                "api_key_env": "TEST_GEMINI_KEY",
            },
            {
                "name": "groq",
                "protocol": "openai",
                "base_url": "https://api.groq.com/openai/v1",
                "auth": "inject",
                "api_key_env": "TEST_GROQ_KEY",
            },
        ],
        virtual_models={
            "auto": {"provider": "gemini", "model": "gemini-3-flash-preview"},
            "fast": {"provider": "groq", "model": "openai/gpt-oss-120b"},
            "smart": {"provider": "gemini", "model": "gemini-2.5-pro"},
        },
        defaults={"anthropic": None, "openai": "gemini"},
    )


@pytest.fixture
async def gclient(make_app, monkeypatch):
    monkeypatch.setenv("TEST_GEMINI_KEY", "g-key")
    monkeypatch.setenv("TEST_GROQ_KEY", "q-key")
    app = make_app(gemini_settings())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://inferno", timeout=10
    ) as c:
        yield c


def _chunk(obj) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


# Gemini-style stream: tool call WITHOUT "index", signature in extra_content.
GEMINI_TOOL_STREAM = [
    _chunk({"choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [{
        "id": "call_bash_1", "type": "function",
        "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"},
        "extra_content": {"google": {"thought_signature": SIG}},
    }]}}]}),
    _chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 9}}),
    b"data: [DONE]\n\n",
]


def second_turn(call_id: str, with_parallel: bool = False) -> dict:
    """What OpenCode sends next: history with the tool call, signature dropped."""
    calls = [{"id": call_id, "type": "function",
              "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}]
    if with_parallel:
        calls.append({"id": "call_read_2", "type": "function",
                      "function": {"name": "read", "arguments": "{}"}})
    return {
        "model": "auto",
        "stream": True,
        "messages": [
            {"role": "user", "content": "list files"},
            {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "tool", "tool_call_id": call_id, "content": "a.txt"},
        ],
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {}}}],
    }


def sent_calls(upstream) -> list[dict]:
    return upstream.last.json()["messages"][1]["tool_calls"]


def sig_of(tc: dict) -> str | None:
    return tc.get("extra_content", {}).get("google", {}).get("thought_signature")


async def test_signature_from_stream_is_reattached(gclient, upstream):
    upstream.default = sse_reply(GEMINI_TOOL_STREAM)
    r = await gclient.post("/openai/v1/chat/completions",
                           json={"model": "auto", "stream": True,
                                 "messages": [{"role": "user", "content": "list files"}]})
    assert r.content == b"".join(GEMINI_TOOL_STREAM)  # response still byte-identical

    await gclient.post("/openai/v1/chat/completions", json=second_turn("call_bash_1"))
    assert sig_of(sent_calls(upstream)[0]) == SIG


async def test_signature_from_json_is_reattached(gclient, upstream):
    upstream.default = json_reply({"choices": [{"index": 0, "finish_reason": "tool_calls",
        "message": {"role": "assistant", "tool_calls": [{
            "id": "call_j", "type": "function",
            "function": {"name": "bash", "arguments": "{}"},
            "extra_content": {"google": {"thought_signature": SIG}}}]}}]})
    await gclient.post("/openai/v1/chat/completions",
                       json={"model": "auto", "messages": [{"role": "user", "content": "x"}]})
    await gclient.post("/openai/v1/chat/completions", json=second_turn("call_j"))
    assert sig_of(sent_calls(upstream)[0]) == SIG


async def test_unknown_call_gets_skip_sentinel_on_first_call_only(gclient, upstream):
    upstream.default = sse_reply(GEMINI_TOOL_STREAM)
    await gclient.post("/openai/v1/chat/completions",
                       json=second_turn("call_from_before_restart", with_parallel=True))
    calls = sent_calls(upstream)
    assert sig_of(calls[0]) == SKIP_SIGNATURE
    assert sig_of(calls[1]) is None


async def test_existing_signature_is_kept(gclient, upstream):
    upstream.default = sse_reply(GEMINI_TOOL_STREAM)
    body = second_turn("call_x")
    body["messages"][1]["tool_calls"][0]["extra_content"] = {"google": {"thought_signature": "own"}}
    raw = json.dumps(body).encode()
    await gclient.post("/openai/v1/chat/completions", content=raw,
                       headers={"content-type": "application/json"})
    assert sig_of(sent_calls(upstream)[0]) == "own"


async def test_non_gemini_provider_untouched(gclient, upstream):
    upstream.default = sse_reply(GEMINI_TOOL_STREAM)
    body = second_turn("call_bash_1")
    body["model"] = "fast"
    await gclient.post("/openai/v1/chat/completions", json=body)
    assert sig_of(sent_calls(upstream)[0]) is None
    assert upstream.last.url.host == "api.groq.com"


def test_request_without_tool_calls_is_byte_identical():
    q = GeminiThoughtSignatures()
    body = b'{"model":"m","messages":[{"role":"user","content":"hi"}]}'
    assert q.patch_request(body) is None
    assert q.patch_request(b"not json") is None


def test_stream_observer_handles_split_chunks():
    q = GeminiThoughtSignatures()
    obs = q.stream_observer()
    data = b"".join(GEMINI_TOOL_STREAM)
    for i in range(len(data)):
        obs.feed(data[i:i + 1])
    patched = json.loads(q.patch_request(json.dumps(second_turn("call_bash_1")).encode()))
    assert sig_of(patched["messages"][1]["tool_calls"][0]) == SIG


def test_auto_detection_and_unknown_quirk():
    gem = ProviderConfig(name="g", protocol="openai", base_url=GEMINI_URL)
    other = ProviderConfig(name="o", protocol="openai", base_url="https://api.groq.com/openai/v1")
    assert [q.name for q in build_quirks(gem)] == ["gemini_thought_signatures"]
    assert build_quirks(other) == []
    with pytest.raises(ValueError):
        build_quirks(ProviderConfig(name="x", protocol="openai", base_url="http://x",
                                    quirks=["nope"]))
