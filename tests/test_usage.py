from __future__ import annotations

import json

import pytest

import fixtures as fx
from inferno.models import Usage
from inferno.observability.usage import SSETap, extract_json_usage, summarize_request


def _usage_dict(u: Usage) -> dict:
    return {k: v for k, v in u.model_dump().items() if v is not None}


def run_tap(protocol: str, chunks: list[bytes]):
    tap = SSETap(protocol)
    for c in chunks:
        tap.feed(c)
    usage, stop = tap.finish()
    return _usage_dict(usage), stop, tap.error_type, tap.event_count


STREAMS = {
    "anthropic": (fx.ANTHROPIC_SSE_BYTES, fx.ANTHROPIC_SSE_USAGE, fx.ANTHROPIC_SSE_STOP),
    "openai": (fx.OPENAI_SSE_BYTES, fx.OPENAI_SSE_USAGE, fx.OPENAI_SSE_STOP),
}


# ---------------------------------------------------------------- SSETap: basic


def test_anthropic_tap_whole_stream():
    usage, stop, err, n = run_tap("anthropic", fx.ANTHROPIC_SSE_CHUNKS)
    assert usage == fx.ANTHROPIC_SSE_USAGE  # output from message_delta overrides message_start's 1
    assert stop == "tool_use"
    assert err is None
    assert n == fx.ANTHROPIC_SSE_EVENT_COUNT


def test_openai_tap_whole_stream():
    usage, stop, err, n = run_tap("openai", fx.OPENAI_SSE_CHUNKS)
    assert usage == fx.OPENAI_SSE_USAGE
    assert stop == "tool_calls"
    assert err is None
    # [DONE] may or may not be counted as an event
    assert n in (fx.OPENAI_SSE_JSON_EVENT_COUNT, fx.OPENAI_SSE_JSON_EVENT_COUNT + 1)


# ---------------------------------------------------------------- SSETap: chunking invariance


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
def test_tap_split_at_every_offset(protocol):
    data, exp_usage, exp_stop = STREAMS[protocol]
    reference = run_tap(protocol, [data])
    assert reference[0] == exp_usage and reference[1] == exp_stop
    for i in range(len(data) + 1):
        got = run_tap(protocol, [data[:i], data[i:]])
        assert got == reference, f"split at byte {i} changed the result"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
def test_tap_one_byte_chunks(protocol):
    data, exp_usage, exp_stop = STREAMS[protocol]
    got = run_tap(protocol, [data[i : i + 1] for i in range(len(data))])
    assert got == run_tap(protocol, [data])
    assert got[0] == exp_usage and got[1] == exp_stop


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
def test_tap_three_way_splits_through_multibyte_chars(protocol):
    data, _, _ = STREAMS[protocol]
    reference = run_tap(protocol, [data])
    # offsets inside every multi-byte UTF-8 sequence
    idx = [i for i, b in enumerate(data) if 0x80 <= b < 0xC0]
    assert idx, "fixture should contain non-ASCII text"
    for i in idx:
        assert run_tap(protocol, [data[:i], data[i : i + 3], data[i + 3 :]]) == reference


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
def test_tap_crlf_separators(protocol):
    data, exp_usage, exp_stop = STREAMS[protocol]
    crlf = data.replace(b"\n", b"\r\n")
    assert b"\r\n\r\n" in crlf
    usage, stop, err, n = run_tap(protocol, [crlf])
    assert usage == exp_usage and stop == exp_stop and err is None
    # and split at every offset too (a \r\n pair may be split across chunks)
    for i in range(0, len(crlf) + 1, 7):
        assert run_tap(protocol, [crlf[:i], crlf[i:]])[:2] == (exp_usage, exp_stop)
    # 1-byte chunks: the "\r" | "\n" split happens at every separator
    assert run_tap(protocol, [crlf[i : i + 1] for i in range(len(crlf))])[:2] == (exp_usage, exp_stop)


def test_tap_no_space_after_colon_and_comments():
    # SSE allows "data:{...}" without a space, and ":" comment lines (keepalives)
    data = fx.ANTHROPIC_SSE_BYTES.replace(b"data: ", b"data:").replace(b"event: ", b"event:")
    data = b": keepalive\n\n" + data
    usage, stop, err, _ = run_tap("anthropic", [data])
    assert usage == fx.ANTHROPIC_SSE_USAGE and stop == "tool_use" and err is None


# ---------------------------------------------------------------- SSETap: robustness


def test_tap_malformed_json_ignored_anthropic():
    bad = b"event: content_block_delta\ndata: {not json at all\n\n"
    events = list(fx.ANTHROPIC_SSE_EVENTS)
    events.insert(3, bad)
    events.insert(0, b"data: \xff\xfe garbage\n\n")
    usage, stop, err, _ = run_tap("anthropic", events)
    assert usage == fx.ANTHROPIC_SSE_USAGE
    assert stop == "tool_use"


def test_tap_malformed_json_ignored_openai():
    events = list(fx.OPENAI_SSE_EVENTS)
    events.insert(2, b"data: {\"choices\": [\n\n")
    usage, stop, _, _ = run_tap("openai", events)
    assert usage == fx.OPENAI_SSE_USAGE
    assert stop == "tool_calls"


def test_tap_error_event_sets_error_type():
    events = fx.ANTHROPIC_SSE_EVENTS[:5] + [fx.ANTHROPIC_SSE_ERROR_EVENT]
    usage, stop, err, _ = run_tap("anthropic", events)
    assert err
    assert "overloaded" in err
    assert usage.get("input_tokens") == 472  # usage seen before the error is kept


def test_tap_truncated_stream_does_not_raise():
    data = fx.ANTHROPIC_SSE_BYTES[: len(fx.ANTHROPIC_SSE_BYTES) // 2]
    usage, stop, _, _ = run_tap("anthropic", [data])
    assert usage.get("input_tokens") == 472
    assert stop is None


def test_tap_finish_with_no_data():
    for proto in ("anthropic", "openai"):
        usage, stop, err, n = run_tap(proto, [])
        assert usage == {} and stop is None and err is None and n == 0


# ---------------------------------------------------------------- extract_json_usage


def test_extract_json_usage_anthropic():
    usage, stop = extract_json_usage("anthropic", fx.ANTHROPIC_MESSAGE_RESPONSE_BYTES)
    assert _usage_dict(usage) == fx.ANTHROPIC_MESSAGE_USAGE
    assert stop == "tool_use"


def test_extract_json_usage_openai():
    usage, stop = extract_json_usage("openai", fx.OPENAI_CHAT_RESPONSE_BYTES)
    d = _usage_dict(usage)
    assert d["input_tokens"] == 1117
    assert d["output_tokens"] == 46
    assert stop == "tool_calls"


def test_gemini_hidden_thinking_tokens_json():
    # Gemini's OpenAI endpoint leaves thinking out of completion_tokens; only total_tokens has it
    body = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "No"}}],
                       "usage": {"prompt_tokens": 13, "completion_tokens": 1,
                                 "total_tokens": 391}}).encode()
    usage, _ = extract_json_usage("openai", body)
    assert (usage.output_tokens, usage.thinking_tokens) == (1, 377)


def test_gemini_hidden_thinking_tokens_stream():
    usage, stop, _, _ = run_tap("openai", [
        b'data: {"choices":[{"delta":{"content":"No"}}]}\n\n',
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":13,'
        b'"completion_tokens":1,"total_tokens":391}}\n\n',
        b"data: [DONE]\n\n"])
    assert usage["thinking_tokens"] == 377 and stop == "stop"


def test_no_thinking_tokens_when_total_adds_up():
    # Groq/OpenAI count reasoning inside completion_tokens: nothing hidden
    body = json.dumps({"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                                 "completion_tokens_details": {"reasoning_tokens": 3}}}).encode()
    usage, _ = extract_json_usage("openai", body)
    assert usage.thinking_tokens is None


@pytest.mark.parametrize("proto", ["anthropic", "openai"])
@pytest.mark.parametrize("body", [b"", b"not json", b"[1,2]", b'{"usage": null}', b'{"error":{"x":1}}'])
def test_extract_json_usage_tolerates_garbage(proto, body):
    usage, stop = extract_json_usage(proto, body)
    assert usage.input_tokens is None and usage.output_tokens is None
    assert stop is None


# ---------------------------------------------------------------- summarize_request


def test_summarize_request_anthropic():
    out = summarize_request("anthropic", fx.ANTHROPIC_REQUEST)
    assert out["message_count"] == 3
    assert out["tool_count"] == 2
    assert out["tool_names"] == ["Read", "Bash"]


def test_summarize_request_openai():
    out = summarize_request("openai", json.loads(fx.openai_request_bytes()))
    assert out["message_count"] == 2
    assert out["tool_count"] == 2
    assert out["tool_names"] == ["read_file", "write_file"]


@pytest.mark.parametrize("proto", ["anthropic", "openai"])
def test_summarize_request_no_tools(proto):
    out = summarize_request(proto, {"model": "x", "messages": [{"role": "user", "content": "hi"}]})
    assert out["message_count"] == 1
    assert out["tool_count"] in (0, None)
    assert not out["tool_names"]


def test_summarize_request_contains_no_content():
    out = summarize_request("anthropic", fx.ANTHROPIC_REQUEST)
    assert "résumé" not in json.dumps(out, ensure_ascii=False)
