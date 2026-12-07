"""Cloudflare Workers AI reranker (default @cf/baai/bge-reranker-base).

Not a chat model: given a query and a list of texts it returns one relevance score per text.
API: POST {base_url}/run/{model}
  request  {"query": str, "contexts": [{"text": str}, ...]}
  response {"success": true, "result": {"response": [{"id": int, "score": float}, ...]}}
Free tier: 10k neurons/day. Every call is best effort: any failure returns None.
"""

from __future__ import annotations

import math

import httpx

from inferno.config import ServiceConfig
from inferno.observability.logs import logger

MAX_QUERY_CHARS = 2000
MAX_TEXT_CHARS = 4000  # the reranker's window is ~512 tokens; head of the text is what it sees


def _unit(score: float) -> float:
    """Scores are probabilities in recent model versions; squash raw logits just in case."""
    return score if 0.0 <= score <= 1.0 else 1.0 / (1.0 + math.exp(-score))


class CloudflareReranker:
    def __init__(self, config: ServiceConfig, client: httpx.AsyncClient) -> None:
        self.config = config
        self.client = client

    @property
    def available(self) -> bool:
        return self.config.available()

    async def scores(self, query: str, texts: list[str]) -> list[float] | None:
        key = self.config.api_key()
        if not key or not self.available or not texts:
            return None
        payload = {"query": query[:MAX_QUERY_CHARS],
                   "contexts": [{"text": t[:MAX_TEXT_CHARS]} for t in texts]}
        try:
            resp = await self.client.post(
                f"{self.config.base_url}/run/{self.config.model}", json=payload,
                headers={"authorization": f"Bearer {key}"}, timeout=self.config.timeout_seconds)
        except httpx.HTTPError as exc:
            logger.warning("cloudflare reranker call failed: %s", type(exc).__name__)
            return None
        if resp.status_code != 200:
            logger.warning("cloudflare reranker returned HTTP %s", resp.status_code)
            return None
        try:
            items = resp.json()["result"]["response"]
            out = [0.0] * len(texts)
            for item in items:
                idx = int(item["id"])
                if 0 <= idx < len(texts):
                    out[idx] = _unit(float(item["score"]))
            return out
        except (ValueError, KeyError, TypeError):
            logger.warning("cloudflare reranker returned an unreadable body")
            return None
