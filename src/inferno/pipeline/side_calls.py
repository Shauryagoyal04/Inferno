"""Stage: route agent side calls to a faster virtual model.

Coding agents make small auxiliary calls next to the real work: session titles, summaries,
compaction. They carry no tool definitions and need little intelligence, but by default they go
to the same model as the main loop (baseline 001: a title call took 17 s on Gemini).

Rule: a request with no tools whose virtual model is in `from_models` is sent to the `to`
virtual model instead. Same-protocol targets only; anything else passes through untouched.
"""

from __future__ import annotations

from inferno.config import SideCallConfig
from inferno.forwarder import rewrite_model
from inferno.pipeline.base import Handled, StepContext
from inferno.registry import ModelRegistry, ResolutionError


def has_tools(json_obj: dict | None) -> bool:
    tools = json_obj.get("tools") if json_obj else None
    return isinstance(tools, list) and len(tools) > 0


class SideCallRouter:
    name = "side_call_router"

    def __init__(self, config: SideCallConfig, registry: ModelRegistry) -> None:
        self.config = config
        self.registry = registry

    async def process(self, ctx: StepContext) -> Handled | None:
        req, target = ctx.request, ctx.target
        if req.json is None or has_tools(req.json):
            return None
        if target.virtual_model not in self.config.from_models:
            return None
        try:
            new = self.registry.resolve(req.ingress, self.config.to)
        except ResolutionError:
            return None  # e.g. `fast` lives on another protocol: leave the request alone
        if (new.provider, new.model) == (target.provider, target.model):
            return None
        new.virtual_model = target.virtual_model  # keep stats grouped by what the agent asked for
        ctx.target = new
        ctx.body = rewrite_model(ctx.body, new.model)
        ctx.notes["routed_by"] = self.name
        return None
