"""Internal data types shared across modules."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from inferno.config import Protocol


@dataclass
class Target:
    """Where a request will be sent."""

    provider: str
    model: str
    protocol: Protocol
    virtual_model: str | None = None  # set when resolved from a virtual model


@dataclass
class ProxyRequest:
    """An incoming agent request, as received. `body` is the original bytes."""

    request_id: str
    ingress: Protocol
    method: str
    path: str  # upstream-relative path, e.g. "/v1/messages" or "/chat/completions"
    query: str
    headers: dict[str, str]  # lower-cased names
    body: bytes
    json: dict[str, Any] | None  # parsed body if JSON object, else None (read-only view)
    received_at: float = field(default_factory=time.time)

    @property
    def model(self) -> str | None:
        return self.json.get("model") if self.json else None

    @property
    def stream(self) -> bool:
        return bool(self.json.get("stream")) if self.json else False

    @staticmethod
    def new_id() -> str:
        return "inf_" + uuid.uuid4().hex[:20]


class Usage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    # Thinking tokens the provider bills but leaves out of output_tokens. Gemini's OpenAI endpoint
    # reports them only as total_tokens - prompt_tokens - completion_tokens. Providers that count
    # reasoning inside completion_tokens (Groq, OpenAI) leave this None.
    thinking_tokens: int | None = None


class RequestRecord(BaseModel):
    """One completed proxied request. Metadata only; never conversation content."""

    request_id: str
    started_at: float  # unix seconds
    ingress: str
    endpoint: str
    requested_model: str | None = None
    virtual_model: str | None = None
    provider: str | None = None
    upstream_model: str | None = None
    stream: bool = False
    status_code: int | None = None
    latency_ms: float | None = None  # total, until last byte
    ttfb_ms: float | None = None  # time to first upstream byte
    usage: Usage = Field(default_factory=Usage)
    stop_reason: str | None = None
    message_count: int | None = None
    tool_count: int | None = None
    tool_names: list[str] = Field(default_factory=list)
    request_bytes: int = 0
    response_bytes: int = 0
    error_type: str | None = None  # e.g. upstream_429, upstream_timeout, client_disconnect
    error_message: str | None = None
    estimated_cost_usd: float | None = None
    label: str | None = None  # benchmark run/task label active when the request arrived
    routed_by: str | None = None  # pipeline stage that changed the target, if any
    handled_by: str | None = None  # pipeline stage that answered the request itself, if any
    pipeline: dict[str, Any] = Field(default_factory=dict)  # stage notes: decisions, no content
