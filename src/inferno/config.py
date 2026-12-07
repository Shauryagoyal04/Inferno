"""Configuration: Pydantic models loaded from a YAML file, with env-var secrets."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

Protocol = Literal["anthropic", "openai"]


class ProviderConfig(BaseModel):
    """One upstream provider."""

    name: str
    protocol: Protocol
    base_url: str  # e.g. https://api.anthropic.com  or  https://api.groq.com/openai/v1
    auth: Literal["passthrough", "inject"] = "inject"
    api_key_env: str | None = None  # env var holding the key when auth == inject
    extra_headers: dict[str, str] = Field(default_factory=dict)
    timeout_seconds: float = 600.0
    quirks: list[str] = Field(default_factory=list)  # provider compatibility fixes, see providers/quirks.py

    @model_validator(mode="after")
    def _expand_env(self) -> "ProviderConfig":
        # Allows e.g. base_url: https://api.cloudflare.com/client/v4/accounts/${CF_ACCOUNT_ID}/ai/v1
        self.base_url = os.path.expandvars(self.base_url).rstrip("/")
        return self

    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) if self.api_key_env else None


class TargetConfig(BaseModel):
    provider: str
    model: str


class Defaults(BaseModel):
    anthropic: str | None = "anthropic"  # provider name used for anthropic ingress
    openai: str | None = None  # provider name used for openai ingress


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8787
    local_token: str | None = None


class ObservabilityConfig(BaseModel):
    log_format: Literal["json", "pretty"] = "pretty"
    log_level: str = "INFO"
    jsonl_path: str | None = "~/.inferno/requests.jsonl"  # metadata only; None disables
    recent_buffer: int = 500
    capture_bodies: bool = False  # debug only; redacted full bodies to capture_dir
    capture_dir: str = "~/.inferno/captures"


class Price(BaseModel):
    """USD per million tokens."""

    input: float = 0.0
    output: float = 0.0
    cache_write: float | None = None
    cache_read: float | None = None


class SideCallConfig(BaseModel):
    """Route agent side calls (no tools: titles, summaries) to a cheaper/faster virtual model."""

    from_models: list[str] = Field(default_factory=lambda: ["auto", "smart"])
    to: str = "fast"


class FastPathConfig(BaseModel):
    """Answer agent side calls that need no model at all (session titles) inside Inferno."""

    from_models: list[str] = Field(default_factory=lambda: ["auto", "smart", "fast"])
    # Lower-cased substrings of the system prompt that mark a title-generation call.
    title_markers: list[str] = Field(
        default_factory=lambda: ["title generator", "generate a title", "thread title",
                                 "conversation title", "session title"])
    max_title_chars: int = 50


class PrunerConfig(BaseModel):
    """Trim old, large, low-relevance tool outputs before they are sent upstream."""

    from_models: list[str] = Field(default_factory=lambda: ["auto", "smart", "fast"])
    keep_recent: int = 3  # the newest N tool results are never touched
    min_chars: int = 2000  # smaller outputs are never touched
    # Relevance >= this keeps the output whole. Live bge-reranker-base scores (2026-12-07): code
    # the task needs ~0.5-0.6, unrelated listings/logs < 0.001, so 0.1 separates them safely.
    keep_threshold: float = 0.1
    head_chars: int = 800  # what a trimmed output keeps
    tail_chars: int = 400
    scorers: list[Literal["cloudflare", "jev", "rules"]] = Field(
        default_factory=lambda: ["cloudflare", "jev", "rules"])  # first available wins
    rules_trim_over_chars: int = 8000  # rules scorer: trim only outputs bigger than this
    memo_size: int = 20_000


class JevRouterConfig(BaseModel):
    """Per-step choice between a fast and a strong model, decided by rules and Jev."""

    from_models: list[str] = Field(default_factory=lambda: ["auto"])
    fast: str = "fast"  # virtual model for easy steps
    strong: str | None = None  # virtual model for hard steps; None = keep what the agent asked
    fast_steps: list[str] = Field(default_factory=lambda: ["inspect"])
    min_confidence: float = 0.6  # Jev less sure than this -> strong
    strong_probability: float = 0.5  # P(needs strong model) at or above this -> strong
    fast_max_request_bytes: int = 40_000  # bigger requests never go to `fast` (free-tier TPM)


class PipelineConfig(BaseModel):
    stages: list[str] = Field(default_factory=list)  # empty = pure pass-through baseline
    side_call: SideCallConfig = Field(default_factory=SideCallConfig)
    fast_path: FastPathConfig = Field(default_factory=FastPathConfig)
    pruner: PrunerConfig = Field(default_factory=PrunerConfig)
    jev_router: JevRouterConfig = Field(default_factory=JevRouterConfig)


class ServiceConfig(BaseModel):
    """A non-chat model service the pipeline calls itself (Jev, Cloudflare Workers AI)."""

    base_url: str
    api_key_env: str
    model: str
    timeout_seconds: float = 2.0
    zero_data_retention: bool = True  # Jev via Vercel AI Gateway: no retention, no training

    @model_validator(mode="after")
    def _expand_env(self) -> "ServiceConfig":
        self.base_url = os.path.expandvars(self.base_url).rstrip("/")
        return self

    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) or None

    def available(self) -> bool:
        return self.api_key() is not None and "${" not in self.base_url


class ServicesConfig(BaseModel):
    jev: ServiceConfig = Field(default_factory=lambda: ServiceConfig(
        base_url="https://ai-gateway.vercel.sh/v1", api_key_env="AI_GATEWAY_API_KEY",
        model="typesafe-ai/jev", timeout_seconds=2.0))
    cloudflare_reranker: ServiceConfig = Field(default_factory=lambda: ServiceConfig(
        base_url="https://api.cloudflare.com/client/v4/accounts/${CLOUDFLARE_ACCOUNT_ID}/ai",
        api_key_env="CLOUDFLARE_API_TOKEN", model="@cf/baai/bge-reranker-base",
        timeout_seconds=3.0))


class Settings(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    providers: list[ProviderConfig] = Field(default_factory=list)
    virtual_models: dict[str, TargetConfig] = Field(default_factory=dict)
    defaults: Defaults = Field(default_factory=Defaults)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    pricing: dict[str, Price] = Field(default_factory=dict)  # key: "provider/model" or "model"
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    services: ServicesConfig = Field(default_factory=ServicesConfig)

    @model_validator(mode="after")
    def _check_refs(self) -> "Settings":
        names = {p.name for p in self.providers}
        if len(names) != len(self.providers):
            raise ValueError("provider names must be unique")
        for vm, t in self.virtual_models.items():
            if t.provider not in names:
                raise ValueError(f"virtual model {vm!r} references unknown provider {t.provider!r}")
        for proto in ("anthropic", "openai"):
            d = getattr(self.defaults, proto)
            if d is not None and d not in names:
                # Allowed to be missing only if no such provider was configured at all.
                setattr(self.defaults, proto, None)
        return self

    def provider(self, name: str) -> ProviderConfig | None:
        return next((p for p in self.providers if p.name == name), None)


DEFAULT_ANTHROPIC = ProviderConfig(
    name="anthropic",
    protocol="anthropic",
    base_url="https://api.anthropic.com",
    auth="passthrough",
)


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from YAML. With no file, a pass-through Anthropic-only config is used."""
    if path is None:
        env_path = os.environ.get("INFERNO_CONFIG")
        path = Path(env_path) if env_path else None
    if path is None:
        return Settings(providers=[DEFAULT_ANTHROPIC])
    data = yaml.safe_load(Path(path).expanduser().read_text()) or {}
    return Settings.model_validate(data)
