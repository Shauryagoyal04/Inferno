"""Stage: answer steps that need no model at all, inside Inferno.

Today: session-title calls. Coding agents ask the main model to name each new session (OpenCode
sends a tool-less request whose system prompt is a "title generator"). On a free-tier thinking
model that costs one call from the daily quota and ~10 s. A title made from the user's own first
line is good enough for a sidebar label, so this stage builds it locally and replies in the
agent's protocol (JSON or SSE). Zero tokens, ~0 ms.

Only tool-less requests on the configured virtual models whose system prompt matches a title
marker are answered. Everything else passes through.
"""

from __future__ import annotations

import re

from inferno.config import FastPathConfig
from inferno.pipeline.base import Handled, StepContext
from inferno.pipeline.conversation import Conversation
from inferno.pipeline.synth import reply

TITLE_MODEL = "inferno/title"
_PREFIX = re.compile(
    r"^\s*(generate|create|write|make)\s+(a\s+)?(short\s+)?(title|name)\b[^:\n]*:\s*", re.I)
_TAGGED = re.compile(r"</?[a-z_-]+>", re.I)
_NOISE = re.compile(r"[`*_#>\[\]\"]+")


def make_title(text: str, max_chars: int) -> str:
    """A short title from user text: first meaningful line, cleaned, cut at a word boundary."""
    text = _TAGGED.sub("\n", _PREFIX.sub("", text or ""))
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    line = re.sub(r"\s+", " ", _NOISE.sub("", line)).strip(" .:-")
    if not line:
        return "New session"
    if len(line) > max_chars:
        cut = line[: max_chars + 1].rsplit(" ", 1)[0]
        line = (cut if len(cut) >= max_chars // 2 else line[:max_chars]).rstrip(" ,.;:-")
    return line[0].upper() + line[1:]


def has_tools(body: dict) -> bool:
    tools = body.get("tools")
    return isinstance(tools, list) and len(tools) > 0


class NoLLMFastPath:
    name = "no_llm_fast_path"

    def __init__(self, config: FastPathConfig) -> None:
        self.config = config
        self.markers = [m.lower() for m in config.title_markers]

    def is_title_call(self, conv: Conversation) -> bool:
        if has_tools(conv.body):
            return False
        system = conv.system_text().lower()
        return any(m in system for m in self.markers)

    async def process(self, ctx: StepContext) -> Handled | None:
        req = ctx.request
        if req.json is None or ctx.target.virtual_model not in self.config.from_models:
            return None
        conv = Conversation(req.ingress, req.json)
        if not self.is_title_call(conv):
            return None
        title = make_title(conv.latest_user(), self.config.max_title_chars)
        ctx.notes["fast_path"] = "title"
        return reply(req.ingress, req.json, title, TITLE_MODEL)
