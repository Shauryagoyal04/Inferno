"""Stage: pick a fast or a strong model for each agent step.

Most agent steps are easy (read a file, grep, run the tests) and a fast model does them as well
as a strong one, in a fraction of the time. Some steps need the strong model: writing code,
working out why something failed, planning. This stage decides per step, in this order:

  1. Rules (free, ~0 ms)
     * first step of a task              -> keep (the agent plans; quality matters most)
     * last tool result looks like a failure -> strong (escalate: debug with the best model)
     * request bigger than fast_max_request_bytes -> keep (free fast tiers have small TPM limits)
  2. Jev (one decision call, input tokens only)
     choice `step`: inspect | edit | diagnose | answer   and   predicate `needs_strong`
     -> fast when the step is in `fast_steps`, Jev is confident, and needs_strong is unlikely
     -> strong otherwise
  3. Anything missing (no key, timeout, refusal) -> keep what the agent asked for.

Jev sees a compact state (task, latest instruction, last tool output excerpt, progress), never
the full transcript: it has a ~32k context and is billed per input token.
Routing only changes the model field, and only to targets on the same protocol.
"""

from __future__ import annotations

import json

from inferno.config import JevRouterConfig
from inferno.forwarder import rewrite_model
from inferno.models import Target
from inferno.pipeline.base import Handled, StepContext
from inferno.pipeline.conversation import Conversation, looks_like_error
from inferno.registry import ModelRegistry, ResolutionError
from inferno.services.jev import JevClient

STEP_CHOICES = [
    {"value": "inspect", "description": "Gather information with a simple tool call: read or "
                                        "list files, search code, run an existing command."},
    {"value": "edit", "description": "Write new code or change existing code or files."},
    {"value": "diagnose", "description": "Work out why something failed, or plan a non-trivial "
                                         "multi-step approach."},
    {"value": "answer", "description": "Reply to the user or summarise results; no more tools."},
]
QUESTIONS = [
    {"name": "step", "type": "choice", "choices": STEP_CHOICES,
     "instructions": "A coding agent is working on the task. Given its progress and the latest "
                     "tool output, what kind of step comes next?"},
    {"name": "needs_strong", "type": "predicate",
     "instructions": "Does the next step need careful reasoning: writing non-trivial code, "
                     "debugging a failure, or changing several files consistently?"},
]


def excerpt(text: str, head: int = 1200, tail: int = 800) -> str:
    if len(text) <= head + tail:
        return text
    return f"{text[:head]}\n…[{len(text) - head - tail:,} chars omitted]…\n{text[-tail:]}"


def step_state(conv: Conversation) -> str:
    """The compact state Jev decides on. Kept small on purpose (cost = input tokens)."""
    results = conv.tool_results()
    last = results[-1] if results and conv.last_message_is_tool_result() else None
    state = {
        "task": excerpt(conv.goal(), 2000, 500),
        "latest_instruction": excerpt(conv.latest_user(), 1000, 300),
        "steps_taken": conv.assistant_turns(),
        "tools_available": conv.tools[:40],
        "last_assistant_note": excerpt(conv.last_assistant_text(), 600, 200),
        "last_tool": None if last is None else {
            "name": last.tool_name, "chars": len(last.text), "output": excerpt(last.text)},
    }
    return json.dumps(state, ensure_ascii=False)


class JevRouter:
    name = "jev_router"

    def __init__(self, config: JevRouterConfig, registry: ModelRegistry,
                 jev: JevClient | None) -> None:
        self.config = config
        self.registry = registry
        self.jev = jev

    def _target(self, ctx: StepContext, virtual: str | None) -> Target | None:
        if virtual is None:
            return None
        try:
            return self.registry.resolve(ctx.request.ingress, virtual)
        except ResolutionError:
            return None  # other protocol: leave the request alone

    def _route(self, ctx: StepContext, new: Target | None, why: str) -> None:
        ctx.notes["router"] = {**ctx.notes.get("router", {}), "decision": why}
        if new is None or (new.provider, new.model) == (ctx.target.provider, ctx.target.model):
            return
        new.virtual_model = ctx.target.virtual_model  # stats stay grouped by what was asked
        ctx.target = new
        ctx.body = rewrite_model(ctx.body, new.model)
        ctx.notes["routed_by"] = self.name

    async def process(self, ctx: StepContext) -> Handled | None:
        cfg, req = self.config, ctx.request
        if req.json is None or ctx.target.virtual_model not in cfg.from_models:
            return None
        tools = req.json.get("tools")
        if not isinstance(tools, list) or not tools:
            return None  # side calls are other stages' business
        conv = Conversation(req.ingress, req.json)
        strong = self._target(ctx, cfg.strong)

        if conv.assistant_turns() == 0:
            return self._route(ctx, None, "keep:first_step")
        results = conv.tool_results()
        if conv.last_message_is_tool_result() and results and (
                results[-1].is_error or looks_like_error(results[-1].text)):
            return self._route(ctx, strong, "strong:last_tool_failed")
        if len(ctx.body) > cfg.fast_max_request_bytes:
            return self._route(ctx, None, "keep:too_big_for_fast")
        if self.jev is None or not self.jev.available:
            return self._route(ctx, None, "keep:no_jev")

        decision = await self.jev.decide(step_state(conv), QUESTIONS)
        if decision is None:
            return self._route(ctx, None, "keep:jev_unavailable")
        step, confidence = decision.choice("step")
        p_strong = decision.probability("needs_strong")
        ctx.notes["router"] = {"step": step, "confidence": confidence, "p_strong": p_strong,
                               "jev_ms": decision.latency_ms,
                               "jev_input_tokens": decision.input_tokens}
        if step is None or p_strong is None:
            return self._route(ctx, None, "keep:jev_refused")
        if (step in cfg.fast_steps and confidence >= cfg.min_confidence
                and p_strong < cfg.strong_probability):
            return self._route(ctx, self._target(ctx, cfg.fast), f"fast:{step}")
        return self._route(ctx, strong, f"strong:{step}")
