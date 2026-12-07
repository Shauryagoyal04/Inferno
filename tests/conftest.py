from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent))  # make `fixtures` importable

from inferno.config import Settings  # noqa: E402

from fixtures import MockUpstream  # noqa: E402

GROQ_KEY = "gsk-test-INJECTED-groq-key-777"


def build_settings(**overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "server": {"host": "127.0.0.1", "port": 8787},
        "providers": [
            {
                "name": "anthropic",
                "protocol": "anthropic",
                "base_url": "https://api.anthropic.com",
                "auth": "passthrough",
            },
            {
                "name": "groq",
                "protocol": "openai",
                "base_url": "https://api.groq.com/openai/v1",
                "auth": "inject",
                "api_key_env": "TEST_GROQ_KEY",
            },
        ],
        "virtual_models": {
            "auto": {"provider": "groq", "model": "llama-3.3-70b-versatile"},
            "fast": {"provider": "groq", "model": "llama-3.1-8b-instant"},
            "smart": {"provider": "anthropic", "model": "claude-opus-4-1-20250805"},
        },
        "defaults": {"anthropic": "anthropic", "openai": "groq"},
        "observability": {
            "log_format": "json",
            "log_level": "INFO",
            "jsonl_path": None,
            "recent_buffer": 100,
            "capture_bodies": False,
        },
        "pricing": {},
    }
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(data.get(k), dict):
            data[k] = {**data[k], **v}
        else:
            data[k] = v
    return Settings.model_validate(data)


@pytest.fixture
def settings() -> Settings:
    return build_settings()


@pytest.fixture
def groq_key(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("TEST_GROQ_KEY", GROQ_KEY)
    return GROQ_KEY


@pytest.fixture
def upstream() -> MockUpstream:
    return MockUpstream()


@pytest.fixture
def make_app(upstream: MockUpstream) -> Callable[..., Any]:
    def _make(settings: Settings | None = None, **kw: Any):
        from inferno.app import create_app

        return create_app(settings or build_settings(), transport=upstream.transport, **kw)

    return _make


@pytest.fixture
def app(make_app, settings):
    return make_app(settings)


@pytest.fixture
async def client(app):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://inferno", timeout=10
    ) as c:
        yield c


async def wait_for(predicate: Callable[[], bool], timeout: float = 2.0) -> bool:
    """Records are finalized when a response completes; allow a moment for that to land."""
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        if predicate():
            return True
        if asyncio.get_running_loop().time() > deadline:
            return False
        await asyncio.sleep(0.01)
