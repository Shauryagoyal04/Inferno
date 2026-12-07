"""Pipeline stages: no-LLM fast path, context pruner, Jev step router (Jev/Cloudflare mocked)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from conftest import build_settings
from fixtures import json_reply, raise_reply, read_timeout
from inferno.pipeline.fast_path import make_title

CHAT_OK = {"choices": [{"index": 0, "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"}}],
           "usage": {"prompt_tokens": 5, "completion_tokens": 1}}
TOOLS = [{"type": "function", "function": {"name": n, "parameters": {}}}
         for n in ("bash", "read", "edit")]
TITLE_SYSTEM = "You are a title generator. You output ONLY a thread title. Nothing else."
JEV_PATH = "/v1/decisions"
CF_PATH = "bge-reranker-base"


def make_settings(stages: list[str], **pipeline: Any):
    return build_settings(
        providers=[
            {"name": "gemini", "protocol": "openai", "auth": "inject",
             "api_key_env": "TEST_GEMINI_KEY",
             "base_url": "https://generativelanguage.googleapis.com/v1beta/openai"},
            {"name": "groq", "protocol": "openai", "auth": "inject", "api_key_env": "TEST_GROQ_KEY",
             "base_url": "https://api.groq.com/openai/v1"},
            {"name": "anthropic", "protocol": "anthropic", "auth": "passthrough",
             "base_url": "https://api.anthropic.com"},
        ],
        virtual_models={
            "auto": {"provider": "gemini", "model": "gemini-3-flash-preview"},
            "fast": {"provider": "groq", "model": "openai/gpt-oss-120b"},
            "smart": {"provider": "gemini", "model": "gemini-3.8-flash"},
            "claude": {"provider": "anthropic", "model": "claude-sonnet-4-5"},
        },
        defaults={"anthropic": "anthropic", "openai": "gemini"},
        pipeline={"stages": stages, **pipeline},
    )


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv("TEST_GEMINI_KEY", "g")
    monkeypatch.setenv("TEST_GROQ_KEY", "q")
    monkeypatch.setenv("AI_GATEWAY_API_KEY", "jev-test-key")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-test-token")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct123")


def client_for(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://inferno")


def provider_calls(upstream) -> list:
    return [r for r in upstream.requests
            if not r.url.path.endswith(JEV_PATH) and CF_PATH not in r.url.path]


def tool_texts_of(messages: list[dict]) -> list[str]:
    return [m["content"] for m in messages if m["role"] == "tool"]


def tool_texts(recorded) -> list[str]:
    return tool_texts_of(recorded.json()["messages"])


def jev_answer(step: str, confidence: float, p_strong: float):
    return json_reply({"answers": [
        {"type": "choice", "name": "step", "choice": step, "confidence": confidence,
         "probabilities": []},
        {"type": "predicate", "name": "needs_strong", "probability": p_strong}],
        "usage": {"input_tokens": 321, "output_tokens": 0}})


def agent_turn(n_results: int, size: int = 5000, last_text: str = "fine") -> list[dict]:
    """OpenAI transcript: task, then n tool call/result rounds."""
    msgs: list[dict] = [{"role": "system", "content": "You are a coding agent."},
                        {"role": "user", "content": "Add aqiCategory to src/engine/air.ts"}]
    for i in range(n_results):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{i}", "type": "function",
             "function": {"name": "read", "arguments": "{}"}}]})
        text = last_text if i == n_results - 1 else f"file {i}\n" + ("x" * size)
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "content": text})
    return msgs


# ---------------------------------------------------------------------- no-LLM fast path


def test_make_title():
    assert make_title("Generate a title for this conversation:\nfix the failing aqi tests "
                      "in src/engine please", 30) == "Fix the failing aqi tests in"
    assert make_title("", 50) == "New session"
    assert make_title("`git rebase` explain", 50) == "Git rebase explain"


async def test_title_answered_locally_json(make_app, upstream, keys):
    app = make_app(make_settings(["no_llm_fast_path"]))
    async with client_for(app) as c:
        r = await c.post("/openai/v1/chat/completions", json={
            "model": "auto", "messages": [{"role": "system", "content": TITLE_SYSTEM},
                                          {"role": "user", "content": "explain git rebase"}]})
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "Explain git rebase"
    assert upstream.requests == []  # no model call at all
    rec = app.state.recorder.recent(1)[0]
    assert (rec["provider"], rec["handled_by"]) == ("inferno", "no_llm_fast_path")
    assert app.state.recorder.stats()["pipeline"]["handled"] == {"no_llm_fast_path:title": 1}


async def test_title_answered_locally_openai_stream(make_app, upstream, keys):
    app = make_app(make_settings(["no_llm_fast_path"]))
    async with client_for(app) as c:
        r = await c.post("/openai/v1/chat/completions", json={
            "model": "auto", "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": TITLE_SYSTEM},
                         {"role": "user", "content": "rename seasonOf"}]})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = [ln[6:] for ln in r.text.splitlines() if ln.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
    assert text == "Rename seasonOf"
    assert chunks[-1]["usage"]["total_tokens"] == 0
    assert upstream.requests == []


async def test_title_answered_locally_anthropic_stream(make_app, upstream, keys):
    s = make_settings(["no_llm_fast_path"], fast_path={"from_models": ["claude"]})
    app = make_app(s)
    async with client_for(app) as c:
        r = await c.post("/v1/messages", json={
            "model": "claude", "stream": True, "max_tokens": 50, "system": TITLE_SYSTEM,
            "messages": [{"role": "user", "content": "write tests for rng"}]})
    names = [ln[7:] for ln in r.text.splitlines() if ln.startswith("event: ")]
    assert names == ["message_start", "content_block_start", "content_block_delta",
                     "content_block_stop", "message_delta", "message_stop"]
    assert '"text":"Write tests for rng"' in r.text
    assert upstream.requests == []


async def test_non_title_side_call_passes_through(make_app, upstream, keys):
    upstream.default = json_reply(CHAT_OK)
    app = make_app(make_settings(["no_llm_fast_path"]))
    async with client_for(app) as c:
        await c.post("/openai/v1/chat/completions", json={
            "model": "auto", "messages": [{"role": "system", "content": "Summarize the session"},
                                          {"role": "user", "content": "..."}]})
    assert len(upstream.requests) == 1


async def test_title_marker_with_tools_is_not_a_title_call(make_app, upstream, keys):
    upstream.default = json_reply(CHAT_OK)
    app = make_app(make_settings(["no_llm_fast_path"]))
    async with client_for(app) as c:
        await c.post("/openai/v1/chat/completions", json={
            "model": "auto", "tools": TOOLS,
            "messages": [{"role": "system", "content": TITLE_SYSTEM},
                         {"role": "user", "content": "x"}]})
    assert len(upstream.requests) == 1


# ---------------------------------------------------------------------- context pruner


async def test_pruner_trims_low_relevance_old_outputs(make_app, upstream, keys):
    upstream.default = json_reply(CHAT_OK)
    # 6 results, keep_recent 3 -> results 0,1,2 are candidates
    upstream.on(CF_PATH, json_reply({"success": True, "result": {"response": [
        {"id": 0, "score": 0.05}, {"id": 1, "score": 0.9}, {"id": 2, "score": 0.02}]}}))
    app = make_app(make_settings(["context_pruner"]))
    async with client_for(app) as c:
        await c.post("/openai/v1/chat/completions",
                     json={"model": "auto", "tools": TOOLS, "messages": agent_turn(6)})
    cf = [r for r in upstream.requests if CF_PATH in r.url.path]
    assert len(cf) == 1
    assert cf[0].url.path == "/client/v4/accounts/acct123/ai/run/@cf/baai/bge-reranker-base"
    assert cf[0].headers["authorization"] == "Bearer cf-test-token"
    assert "aqiCategory" in cf[0].json()["query"]

    sent = provider_calls(upstream)[-1].json()["messages"]
    tool_texts = [m["content"] for m in sent if m["role"] == "tool"]
    assert "inferno: trimmed" in tool_texts[0] and len(tool_texts[0]) < 1500
    assert tool_texts[1].startswith("file 1") and len(tool_texts[1]) > 5000  # relevant: kept
    assert "inferno: trimmed" in tool_texts[2]
    assert tool_texts[3:] == [m["content"] for m in agent_turn(6) if m["role"] == "tool"][3:]
    notes = app.state.recorder.recent(1)[0]["pipeline"]["pruner"]
    assert notes["trimmed"] == 2 and notes["scorer"] == "cloudflare"


async def test_pruner_decisions_are_sticky_for_prompt_caching(make_app, upstream, keys):
    upstream.default = json_reply(CHAT_OK)
    upstream.on(CF_PATH, json_reply({"success": True, "result": {"response": [
        {"id": 0, "score": 0.05}]}}))
    app = make_app(make_settings(["context_pruner"]))
    async with client_for(app) as c:
        await c.post("/openai/v1/chat/completions",
                     json={"model": "auto", "tools": TOOLS, "messages": agent_turn(4)})
        first = provider_calls(upstream)[-1].json()["messages"]
        # next step: one more result; the reranker would now say "relevant" for everything
        upstream.on(CF_PATH, json_reply({"success": True, "result": {"response": [
            {"id": 0, "score": 0.99}]}}))
        await c.post("/openai/v1/chat/completions",
                     json={"model": "auto", "tools": TOOLS, "messages": agent_turn(5)})
        second = provider_calls(upstream)[-1].json()["messages"]
    # the prefix sent last time is sent again byte for byte
    assert second[: len(first) - 1] == first[:-1]
    cf = [r for r in upstream.requests if CF_PATH in r.url.path]
    assert len(cf) == 2 and len(cf[1].json()["contexts"]) == 1  # only the newly aged output


async def test_pruner_falls_back_to_rules_without_keys(make_app, upstream, monkeypatch):
    monkeypatch.setenv("TEST_GEMINI_KEY", "g")
    upstream.default = json_reply(CHAT_OK)
    s = make_settings(["context_pruner"], pruner={"rules_trim_over_chars": 4000})
    app = make_app(s)
    async with client_for(app) as c:
        await c.post("/openai/v1/chat/completions",
                     json={"model": "auto", "tools": TOOLS, "messages": agent_turn(5)})
    assert all(CF_PATH not in r.url.path and not r.url.path.endswith(JEV_PATH)
               for r in upstream.requests)
    notes = app.state.recorder.recent(1)[0]["pipeline"]["pruner"]
    assert (notes["scorer"], notes["trimmed"]) == ("rules", 2)


async def test_pruner_uses_jev_when_cloudflare_is_down(make_app, upstream, keys):
    upstream.default = json_reply(CHAT_OK)
    upstream.on(CF_PATH, json_reply({"errors": ["boom"]}, status=500))
    upstream.on(JEV_PATH, json_reply({"answers": [
        {"type": "score", "name": "o0", "score": 0.0, "confidence": 0.9},
        {"type": "score", "name": "o1", "score": 3.0, "confidence": 0.9}],
        "usage": {"input_tokens": 50}}))
    app = make_app(make_settings(["context_pruner"]))
    async with client_for(app) as c:
        await c.post("/openai/v1/chat/completions",
                     json={"model": "auto", "tools": TOOLS, "messages": agent_turn(5)})
    notes = app.state.recorder.recent(1)[0]["pipeline"]["pruner"]
    assert (notes["scorer"], notes["trimmed"]) == ("jev", 1)


async def test_pruner_leaves_small_recent_and_unlisted_models_alone(make_app, upstream, keys):
    upstream.default = json_reply(CHAT_OK)
    app = make_app(make_settings(["context_pruner"]))
    async with client_for(app) as c:
        small = agent_turn(6, size=100)
        await c.post("/openai/v1/chat/completions",
                     json={"model": "auto", "tools": TOOLS, "messages": small})
        assert tool_texts(provider_calls(upstream)[-1]) == tool_texts_of(small)
        big = agent_turn(6)
        await c.post("/openai/v1/chat/completions",
                     json={"model": "gemini/gemini-3-flash-preview", "tools": TOOLS,
                           "messages": big})  # not a virtual model: never touched
        assert tool_texts(provider_calls(upstream)[-1]) == tool_texts_of(big)
    assert not [r for r in upstream.requests if CF_PATH in r.url.path]


async def test_pruner_handles_anthropic_tool_results(make_app, upstream, keys):
    upstream.default = json_reply({"type": "message", "content": [], "usage": {}})
    upstream.on(CF_PATH, json_reply({"success": True, "result": {"response": [
        {"id": 0, "score": 0.0}]}}))
    s = make_settings(["context_pruner"], pruner={"from_models": ["claude"], "keep_recent": 1})
    app = make_app(s)
    msgs = [{"role": "user", "content": "fix the bug"}]
    for i in range(2):
        msgs.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": f"tu_{i}", "name": "bash", "input": {}}]})
        msgs.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"tu_{i}", "content": "y" * 6000}]})
    async with client_for(app) as c:
        await c.post("/v1/messages", json={"model": "claude", "max_tokens": 10,
                                           "tools": [{"name": "bash"}], "messages": msgs})
    sent = provider_calls(upstream)[-1].json()["messages"]
    assert "inferno: trimmed" in sent[2]["content"][0]["content"]
    assert sent[4]["content"][0]["content"] == "y" * 6000


# ---------------------------------------------------------------------- Jev step router


async def _route(make_app, upstream, messages, stages=("jev_router",), **router):
    upstream.default = json_reply(CHAT_OK)
    app = make_app(make_settings(list(stages), jev_router=router))
    async with client_for(app) as c:
        r = await c.post("/openai/v1/chat/completions",
                         json={"model": "auto", "tools": TOOLS, "messages": messages})
    assert r.status_code == 200
    return app, provider_calls(upstream)[-1], app.state.recorder.recent(1)[0]


async def test_router_sends_easy_step_to_fast(make_app, upstream, keys):
    upstream.on(JEV_PATH, jev_answer("inspect", 0.9, 0.1))
    app, sent, rec = await _route(make_app, upstream, agent_turn(2, size=100))
    assert sent.url.host == "api.groq.com" and sent.json()["model"] == "openai/gpt-oss-120b"
    assert rec["routed_by"] == "jev_router" and rec["virtual_model"] == "auto"
    assert rec["pipeline"]["router"]["decision"] == "fast:inspect"
    jev = [r for r in upstream.requests if r.url.path.endswith(JEV_PATH)][0]
    assert jev.url.host == "ai-gateway.vercel.sh"
    assert jev.headers["authorization"] == "Bearer jev-test-key"
    payload = jev.json()
    assert payload["model"] == "typesafe-ai/jev"
    assert payload["providerOptions"] == {"gateway": {"zeroDataRetention": True}}
    assert [q["name"] for q in payload["questions"]] == ["step", "needs_strong"]
    state = json.loads(payload["input"])
    assert state["steps_taken"] == 2 and state["last_tool"]["name"] == "read"
    stats = app.state.recorder.stats()["pipeline"]
    assert stats["jev_calls"] == 1 and stats["jev_input_tokens"] == 321


@pytest.mark.parametrize("step,conf,p,expected", [
    ("edit", 0.9, 0.9, "strong:edit"),       # hard step
    ("inspect", 0.4, 0.1, "strong:inspect"),  # Jev unsure
    ("inspect", 0.9, 0.8, "strong:inspect"),  # needs reasoning
])
async def test_router_keeps_hard_or_unsure_steps(make_app, upstream, keys, step, conf, p,
                                                 expected):
    upstream.on(JEV_PATH, jev_answer(step, conf, p))
    _, sent, rec = await _route(make_app, upstream, agent_turn(2, size=100))
    assert sent.url.host == "generativelanguage.googleapis.com"
    assert sent.json()["model"] == "gemini-3-flash-preview"
    assert rec["pipeline"]["router"]["decision"] == expected and rec["routed_by"] is None


async def test_router_escalates_to_strong(make_app, upstream, keys):
    upstream.on(JEV_PATH, jev_answer("edit", 0.9, 0.9))
    _, sent, rec = await _route(make_app, upstream, agent_turn(2, size=100), strong="smart")
    assert sent.json()["model"] == "gemini-3.8-flash"
    assert rec["routed_by"] == "jev_router"


async def test_router_rules_need_no_jev_call(make_app, upstream, keys):
    first = [{"role": "user", "content": "do the task"}]
    _, _, rec = await _route(make_app, upstream, first, strong="smart")
    assert rec["pipeline"]["router"]["decision"] == "keep:first_step"
    failing = agent_turn(2, size=100, last_text="FAIL tests/engine.test.ts\nAssertionError")
    _, sent, rec = await _route(make_app, upstream, failing, strong="smart")
    assert rec["pipeline"]["router"]["decision"] == "strong:last_tool_failed"
    assert sent.json()["model"] == "gemini-3.8-flash"
    _, sent, rec = await _route(make_app, upstream, agent_turn(3, size=50_000))
    assert rec["pipeline"]["router"]["decision"] == "keep:too_big_for_fast"
    assert not [r for r in upstream.requests if r.url.path.endswith(JEV_PATH)]


@pytest.mark.parametrize("reply", [json_reply({"error": {"message": "no"}}, status=403),
                                   raise_reply(read_timeout),
                                   json_reply({"answers": [{"type": "refusal", "name": "step"},
                                                           {"type": "refusal",
                                                            "name": "needs_strong"}]})])
async def test_router_keeps_requested_model_when_jev_fails(make_app, upstream, keys, reply):
    upstream.on(JEV_PATH, reply)
    _, sent, rec = await _route(make_app, upstream, agent_turn(2, size=100))
    assert sent.url.host == "generativelanguage.googleapis.com"
    assert rec["pipeline"]["router"]["decision"].startswith("keep:jev_")


async def test_router_without_jev_key_keeps(make_app, upstream, keys, monkeypatch):
    monkeypatch.delenv("AI_GATEWAY_API_KEY")
    _, sent, rec = await _route(make_app, upstream, agent_turn(2, size=100))
    assert rec["pipeline"]["router"]["decision"] == "keep:no_jev"
    assert len(upstream.requests) == 1


async def test_full_pipeline_prunes_then_routes(make_app, upstream, keys):
    upstream.on(JEV_PATH, jev_answer("inspect", 0.95, 0.05))
    upstream.on(CF_PATH, json_reply({"success": True, "result": {"response": [
        {"id": 0, "score": 0.0}, {"id": 1, "score": 0.0}]}}))
    stages = ("no_llm_fast_path", "context_pruner", "jev_router")
    # 5 results of 9k chars: ~45 KB, too big for fast until the pruner trims the old ones
    _, sent, rec = await _route(make_app, upstream, agent_turn(5, size=9000), stages=stages,
                                fast_max_request_bytes=35_000)
    assert rec["pipeline"]["pruner"]["trimmed"] == 2
    assert rec["pipeline"]["router"]["decision"] == "fast:inspect"
    assert sent.url.host == "api.groq.com"


async def test_broken_stage_does_not_break_forwarding(make_app, upstream, keys, monkeypatch):
    from inferno.pipeline import pruner

    async def boom(self, ctx):
        raise RuntimeError("bug")

    monkeypatch.setattr(pruner.ContextPruner, "process", boom)
    _, sent, rec = await _route(make_app, upstream, agent_turn(2, size=100),
                                stages=("context_pruner",))
    assert rec["pipeline"]["stage_errors"] == ["context_pruner"]
