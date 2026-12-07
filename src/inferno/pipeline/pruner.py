"""Stage: trim old, large tool outputs that are no longer relevant to the task.

Agents resend the whole transcript every step, so one big `cat`, test log or grep from step 3 is
paid for again on every later step. This stage looks at tool outputs that are
  * older than the newest `keep_recent` tool results, and
  * longer than `min_chars`,
scores each one's relevance to the task (first user message + latest instruction) and trims the
low scorers to their head and tail with a marker saying how much was cut.

Scorers, first available wins (config `scorers`):
  cloudflare  Workers AI reranker (bge-reranker-base): a relevance score per output, no LLM
  jev         Jev `score` question per output
  rules       no model: trim outputs bigger than `rules_trim_over_chars`

Prompt caching: providers cache the longest unchanged prefix. Every decision is taken once, when
an output first crosses the `keep_recent` line, and remembered by (call id, content hash). Later
requests replay exactly the same bytes, so the prefix before the newest few results never changes
and caches keep hitting.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict

from inferno.config import PrunerConfig
from inferno.pipeline.base import Handled, StepContext
from inferno.pipeline.conversation import Conversation, ToolResult
from inferno.services.cloudflare import CloudflareReranker
from inferno.services.jev import JevClient

KEEP = None  # memo value meaning "send unchanged"


def trimmed(text: str, head: int, tail: int) -> str:
    cut = len(text) - head - tail
    if cut <= 0:
        return text
    return (f"{text[:head]}\n…[inferno: trimmed {cut:,} chars of older output that scored low "
            f"relevance to the current task; re-run the tool if you need it]…\n{text[-tail:]}")


class ContextPruner:
    name = "context_pruner"

    def __init__(self, config: PrunerConfig, reranker: CloudflareReranker | None,
                 jev: JevClient | None) -> None:
        self.config = config
        self.reranker = reranker
        self.jev = jev
        self._memo: OrderedDict[str, str | None] = OrderedDict()

    # -- memo ----------------------------------------------------------------------------

    @staticmethod
    def _key(r: ToolResult) -> str:
        return hashlib.sha256(f"{r.call_id}\0{r.text}".encode()).hexdigest()

    def _remember(self, key: str, value: str | None) -> None:
        self._memo[key] = value
        self._memo.move_to_end(key)
        while len(self._memo) > self.config.memo_size:
            self._memo.popitem(last=False)

    # -- scoring -------------------------------------------------------------------------

    async def _score(self, query: str, texts: list[str]) -> tuple[list[float] | None, str]:
        for scorer in self.config.scorers:
            if scorer == "cloudflare" and self.reranker and self.reranker.available:
                scores = await self.reranker.scores(query, texts)
                if scores is not None:
                    return scores, "cloudflare"
            elif scorer == "jev" and self.jev and self.jev.available:
                scores = await self._jev_scores(query, texts)
                if scores is not None:
                    return scores, "jev"
            elif scorer == "rules":
                big = self.config.rules_trim_over_chars
                return [0.0 if len(t) > big else 1.0 for t in texts], "rules"
        return None, "none"

    async def _jev_scores(self, query: str, texts: list[str]) -> list[float] | None:
        levels = [{"label": "irrelevant"}, {"label": "background"}, {"label": "useful"},
                  {"label": "essential"}]
        state = json.dumps({"task": query[:3000],
                            "outputs": {f"o{i}": t[:3000] for i, t in enumerate(texts)}},
                           ensure_ascii=False)
        questions = [{"name": f"o{i}", "type": "score", "levels": levels,
                      "instructions": f"How much does tool output o{i} still matter for "
                                      "finishing the task? Old exploration, logs and file "
                                      "listings that were already acted on are irrelevant."}
                     for i in range(len(texts))]
        decision = await self.jev.decide(state, questions) if self.jev else None
        if decision is None:
            return None
        out = []
        for i in range(len(texts)):
            s = decision.score(f"o{i}")
            out.append(1.0 if s is None else s / (len(levels) - 1))  # unknown -> keep
        return out

    # -- stage ---------------------------------------------------------------------------

    async def process(self, ctx: StepContext) -> Handled | None:
        cfg = self.config
        if ctx.request.json is None or ctx.target.virtual_model not in cfg.from_models:
            return None
        try:
            body = json.loads(ctx.body)
        except ValueError:
            return None
        conv = Conversation(ctx.request.ingress, body)
        results = conv.tool_results()
        old = results[: max(0, len(results) - cfg.keep_recent)]
        candidates = [r for r in old if len(r.text) > cfg.min_chars and not r.is_error]
        if not candidates:
            return None

        fresh = [r for r in candidates if self._key(r) not in self._memo]
        scorer = "memo"
        if fresh:
            query = f"{conv.goal()}\n\n{conv.latest_user()}".strip()
            scores, scorer = await self._score(query, [r.text for r in fresh])
            for r, s in zip(fresh, scores or [1.0] * len(fresh)):
                keep = s >= cfg.keep_threshold
                self._remember(self._key(r),
                               KEEP if keep else trimmed(r.text, cfg.head_chars, cfg.tail_chars))

        removed = n = 0
        for r in candidates:
            new = self._memo.get(self._key(r))
            if new is not None and new != r.text:
                conv.replace_tool_text(r, new)
                removed += len(r.text) - len(new)
                n += 1
        ctx.notes["pruner"] = {"trimmed": n, "chars_removed": removed, "scored": len(fresh),
                               "scorer": scorer}
        if n:
            ctx.body = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
        return None
