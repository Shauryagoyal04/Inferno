"""Optimization pipeline: the extension point for future stages.

Stages (all opt-in via `pipeline.stages`): no_llm_fast_path, context_pruner, jev_router,
side_call_router. Planned: verifier (Jev) + escalation, quota-aware fallback.

A stage receives the StepContext and may:
  * return None            -> continue to the next stage
  * mutate ctx.target / ctx.body and return None
  * return Handled(...)    -> stop; this response is returned to the agent without forwarding
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol as TypingProtocol, runtime_checkable

from inferno.models import ProxyRequest, Target
from inferno.observability.logs import logger


@dataclass
class StepContext:
    request: ProxyRequest
    target: Target
    body: bytes  # bytes that will be sent upstream; stages may replace
    # Stage annotations, recorded as RequestRecord.pipeline. Metadata only: never message text.
    notes: dict[str, Any] = field(default_factory=dict)


@dataclass
class Handled:
    """A stage produced the full response itself."""

    status_code: int
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)
    model: str | None = None  # what to record as the model that answered (e.g. "inferno/title")


@dataclass
class Forward:
    """Forward ctx.body to ctx.target."""

    ctx: StepContext


@runtime_checkable
class Stage(TypingProtocol):
    name: str

    async def process(self, ctx: StepContext) -> Handled | None: ...


class Pipeline:
    def __init__(self, stages: list[Stage] | None = None) -> None:
        self.stages: list[Stage] = list(stages or [])

    async def run(self, ctx: StepContext) -> Forward | Handled:
        for stage in self.stages:
            try:
                result = await stage.process(ctx)
            except Exception:  # noqa: BLE001 - a broken stage must never break forwarding
                logger.exception("pipeline stage %s failed; continuing without it", stage.name)
                ctx.notes.setdefault("stage_errors", []).append(stage.name)
                continue
            if isinstance(result, Handled):
                ctx.notes.setdefault("handled_by", stage.name)
                return result
        return Forward(ctx)
