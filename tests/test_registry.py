from __future__ import annotations

import pytest

from conftest import build_settings
from inferno.registry import ModelRegistry, ResolutionError


@pytest.fixture
def reg(settings):
    return ModelRegistry(settings)


def test_virtual_model(reg):
    t = reg.resolve("openai", "auto")
    assert (t.provider, t.model, t.protocol) == ("groq", "llama-3.3-70b-versatile", "openai")
    assert t.virtual_model == "auto"


def test_virtual_model_with_inferno_prefix(reg):
    t = reg.resolve("openai", "inferno/fast")
    assert (t.provider, t.model, t.protocol) == ("groq", "llama-3.1-8b-instant", "openai")
    assert t.virtual_model == "fast"


def test_virtual_model_anthropic_ingress(reg):
    t = reg.resolve("anthropic", "smart")
    assert (t.provider, t.model, t.protocol) == ("anthropic", "claude-opus-4-1-20250805", "anthropic")
    assert t.virtual_model == "smart"


def test_provider_alias(reg):
    t = reg.resolve("openai", "groq/some-model")
    assert (t.provider, t.model, t.protocol) == ("groq", "some-model", "openai")
    assert t.virtual_model is None


def test_provider_alias_rest_contains_slashes(reg):
    t = reg.resolve("openai", "groq/meta-llama/x:free")
    assert t.provider == "groq"
    assert t.model == "meta-llama/x:free"


def test_anthropic_alias(reg):
    t = reg.resolve("anthropic", "anthropic/claude-haiku-4-5")
    assert (t.provider, t.model, t.protocol) == ("anthropic", "claude-haiku-4-5", "anthropic")


def test_default_provider_fallback_anthropic(reg):
    t = reg.resolve("anthropic", "claude-sonnet-4-5-20250929")
    assert (t.provider, t.model, t.protocol) == ("anthropic", "claude-sonnet-4-5-20250929", "anthropic")
    assert t.virtual_model is None


def test_default_provider_fallback_openai(reg):
    t = reg.resolve("openai", "qwen/qwen3-32b")  # unknown prefix "qwen" -> default, model unchanged
    assert (t.provider, t.model, t.protocol) == ("groq", "qwen/qwen3-32b", "openai")


def test_unknown_prefix_is_not_a_provider_alias(reg):
    t = reg.resolve("openai", "openai/gpt-oss-120b")  # real Groq model id containing a slash
    assert t.provider == "groq"
    assert t.model == "openai/gpt-oss-120b"


def test_cross_protocol_virtual_model_is_error(reg):
    with pytest.raises(ResolutionError) as ei:
        reg.resolve("anthropic", "auto")  # auto -> groq (openai protocol)
    assert "cross-protocol" in str(ei.value)


def test_cross_protocol_alias_is_error(reg):
    with pytest.raises(ResolutionError) as ei:
        reg.resolve("openai", "anthropic/claude-sonnet-4-5")
    assert "cross-protocol" in str(ei.value)


def test_no_default_provider_is_error():
    s = build_settings(defaults={"anthropic": "anthropic", "openai": None})
    reg = ModelRegistry(s)
    with pytest.raises(ResolutionError):
        reg.resolve("openai", "some-model")
    # aliases still work without a default
    assert reg.resolve("openai", "groq/x").provider == "groq"


def test_list_models_contains_virtual_models(reg):
    names = reg.list_models("openai")
    assert isinstance(names, list)
    assert {"auto", "fast"} <= set(names)
