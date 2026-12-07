"""End-to-end: real uvicorn server, real socket, real streaming client. Proves no buffering."""

from __future__ import annotations

import socket
import threading
import time

import httpx
import pytest

import fixtures as fx
from conftest import build_settings

DELAY = 0.2


def _free_port() -> int:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]
    except OSError as e:  # pragma: no cover
        pytest.skip(f"cannot bind a local port: {e}")


def test_sse_relayed_without_buffering():
    uvicorn = pytest.importorskip("uvicorn")
    from inferno.app import create_app

    upstream = fx.MockUpstream()
    upstream.on("/v1/messages", fx.sse_reply(fx.ANTHROPIC_SSE_CHUNKS, delay=DELAY))
    app = create_app(build_settings(), transport=upstream.transport)

    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            server.should_exit = True
            pytest.skip("uvicorn could not start / bind the port")
        time.sleep(0.02)

    try:
        n = len(fx.ANTHROPIC_SSE_CHUNKS)
        arrivals: list[tuple[float, bytes]] = []
        with httpx.Client(trust_env=False, timeout=30) as c:
            t0 = time.monotonic()
            with c.stream(
                "POST",
                f"http://127.0.0.1:{port}/v1/messages",
                content=fx.anthropic_request_bytes(stream=True),
                headers={"content-type": "application/json", "x-api-key": "k", "anthropic-version": "2023-06-01"},
            ) as resp:
                assert resp.status_code == 200
                for chunk in resp.iter_raw():
                    arrivals.append((time.monotonic() - t0, chunk))
            total = time.monotonic() - t0
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    assert b"".join(c for _, c in arrivals) == fx.ANTHROPIC_SSE_BYTES
    expected_min = DELAY * (n - 1)
    assert total >= expected_min * 0.9
    first = arrivals[0][0]
    assert first < DELAY * 2, f"first chunk after {first:.3f}s (stream total {total:.3f}s): buffered?"
    assert first < total - expected_min * 0.5
    assert len(arrivals) >= n // 2, f"only {len(arrivals)} reads; chunks were coalesced/buffered"


def test_client_disconnect_recorded():
    uvicorn = pytest.importorskip("uvicorn")
    from inferno.app import create_app

    upstream = fx.MockUpstream()
    upstream.on("/v1/messages", fx.sse_reply(fx.ANTHROPIC_SSE_CHUNKS, delay=0.3))
    app = create_app(build_settings(), transport=upstream.transport)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            server.should_exit = True
            pytest.skip("uvicorn could not start / bind the port")
        time.sleep(0.02)
    try:
        with httpx.Client(trust_env=False, timeout=30) as c:
            with c.stream(
                "POST",
                f"http://127.0.0.1:{port}/v1/messages",
                content=fx.anthropic_request_bytes(stream=True),
                headers={"content-type": "application/json", "x-api-key": "k"},
            ) as resp:
                got = b""
                for chunk in resp.iter_raw():  # read past message_start, then hang up
                    got += chunk
                    if len(got) >= len(fx.ANTHROPIC_SSE_EVENTS[0]):
                        break
        rec = app.state.recorder
        deadline = time.monotonic() + 5
        while rec.stats()["total_requests"] < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        recent = rec.recent(1)
        assert recent, "no record written after client disconnect"
        r = recent[0] if isinstance(recent[0], dict) else recent[0].model_dump()
        assert r["error_type"] == "client_disconnect"
        assert r["usage"]["input_tokens"] == 472
    finally:
        server.should_exit = True
        thread.join(timeout=5)
