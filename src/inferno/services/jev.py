"""Jev (TypeSafe AI) decision model via Vercel AI Gateway.

Jev is not a chat model: it reads a state and answers typed questions with probabilities.
API: POST {base_url}/decisions
  request  {"model", "input": str, "questions": [{"name", "type": "choice"|"predicate"|"score",
            "instructions", "choices": [{"value", "description"}] | "levels": [{"label", ...}]}],
            "providerOptions": {"gateway": {"zeroDataRetention": true}}}
  response {"answers": [{"type":"choice","name","choice","confidence","probabilities"},
                        {"type":"predicate","name","probability"},
                        {"type":"score","name","score","confidence","probabilities"},
                        {"type":"refusal","name"}], "usage": {"input_tokens", ...}}
Billing is per input token only ($0.042 / 1M); the state should hold only what the decision needs.
Context: ~32k tokens of input.

Every call is best effort: any failure returns None and the caller falls back to its default.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from inferno.config import ServiceConfig
from inferno.observability.logs import logger

MAX_INPUT_CHARS = 60_000  # ~15k tokens: well inside Jev's 32k context


@dataclass
class Decision:
    answers: dict[str, dict[str, Any]]  # by question name
    input_tokens: int = 0
    latency_ms: float = 0.0
    refused: list[str] = field(default_factory=list)

    def choice(self, name: str) -> tuple[str | None, float]:
        a = self.answers.get(name) or {}
        return a.get("choice"), float(a.get("confidence") or 0.0)

    def probability(self, name: str) -> float | None:
        p = (self.answers.get(name) or {}).get("probability")
        return float(p) if isinstance(p, (int, float)) else None

    def score(self, name: str) -> float | None:
        s = (self.answers.get(name) or {}).get("score")
        return float(s) if isinstance(s, (int, float)) else None


def _error_type(resp: httpx.Response) -> str:
    """The gateway's error type, e.g. customer_verification_required (never the message body)."""
    try:
        err = resp.json().get("error") or {}
        return str(err.get("type") or err.get("code") or "unknown")
    except (ValueError, AttributeError):
        return "unreadable"


class JevClient:
    def __init__(self, config: ServiceConfig, client: httpx.AsyncClient) -> None:
        self.config = config
        self.client = client

    @property
    def available(self) -> bool:
        return self.config.available()

    async def decide(self, state: str, questions: list[dict[str, Any]]) -> Decision | None:
        key = self.config.api_key()
        if not key:
            return None
        payload: dict[str, Any] = {
            "model": self.config.model,
            "input": state[:MAX_INPUT_CHARS],
            "questions": questions,
        }
        if self.config.zero_data_retention:
            payload["providerOptions"] = {"gateway": {"zeroDataRetention": True}}
        started = time.perf_counter()
        try:
            resp = await self.client.post(
                f"{self.config.base_url}/decisions", json=payload,
                headers={"authorization": f"Bearer {key}"},
                timeout=self.config.timeout_seconds)
        except httpx.HTTPError as exc:
            logger.warning("jev call failed: %s", type(exc).__name__)
            return None
        latency = (time.perf_counter() - started) * 1000
        if resp.status_code != 200:
            logger.warning("jev returned HTTP %s (%s)", resp.status_code, _error_type(resp))
            return None
        try:
            body = resp.json()
            answers: dict[str, dict[str, Any]] = {}
            refused: list[str] = []
            for a in body.get("answers") or []:
                if not isinstance(a, dict) or not isinstance(a.get("name"), str):
                    continue
                if a.get("type") == "refusal":
                    refused.append(a["name"])
                else:
                    answers[a["name"]] = a
            tokens = int((body.get("usage") or {}).get("input_tokens") or 0)
        except (ValueError, TypeError, AttributeError):
            logger.warning("jev returned an unreadable body")
            return None
        return Decision(answers, tokens, round(latency, 1), refused)
