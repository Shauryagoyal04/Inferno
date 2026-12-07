"""Recorder: the sink for finished :class:`RequestRecord` objects.

Keeps an in-memory ring buffer of recent records and running aggregates (served by /stats),
appends metadata-only JSON lines to ``observability.jsonl_path``, emits one log line per
request, and optionally captures redacted bodies for debugging. Thread-safe; never raises.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inferno.config import Price, Settings
from inferno.models import RequestRecord
from inferno.observability.logs import (
    PRETTY_EXTRAS_ATTR,
    logger,
    redact_headers,
    redact_json_body,
)

# Number of most recent latency / TTFB samples kept for percentiles.
LATENCY_SAMPLES = 5000

_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9_.-]")


@dataclass
class _Bucket:
    """Running aggregates for one model / provider / virtual model."""

    requests: int = 0
    errors: int = 0
    input: int = 0
    output: int = 0
    cache_read: int = 0
    thinking: int = 0
    latency_sum: float = 0.0
    latency_count: int = 0
    cost: float = 0.0

    def add(self, rec: RequestRecord, is_error: bool) -> None:
        self.requests += 1
        self.errors += int(is_error)
        self.input += rec.usage.input_tokens or 0
        self.output += rec.usage.output_tokens or 0
        self.cache_read += rec.usage.cache_read_input_tokens or 0
        self.thinking += rec.usage.thinking_tokens or 0
        if rec.latency_ms is not None:
            self.latency_sum += rec.latency_ms
            self.latency_count += 1
        self.cost += rec.estimated_cost_usd or 0.0

    def as_dict(self) -> dict[str, Any]:
        avg = self.latency_sum / self.latency_count if self.latency_count else None
        return {
            "requests": self.requests,
            "errors": self.errors,
            "input": self.input,
            "output": self.output,
            "cache_read": self.cache_read,
            "thinking": self.thinking,
            "avg_latency_ms": round(avg, 1) if avg is not None else None,
            "estimated_cost_usd": round(self.cost, 6),
        }


def _percentile(sorted_values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile of an ascending list; None when empty."""
    if not sorted_values:
        return None
    rank = max(1, math.ceil(pct / 100.0 * len(sorted_values)))
    return round(sorted_values[rank - 1], 1)


def _is_error(rec: RequestRecord) -> bool:
    return (rec.status_code is not None and rec.status_code >= 400) or rec.error_type is not None


class Recorder:
    """Collects finished request records. See module docstring."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._obs = settings.observability
        self._lock = threading.Lock()
        self._started = time.monotonic()
        self._recent: deque[dict[str, Any]] = deque(maxlen=max(1, self._obs.recent_buffer))
        self._latencies: deque[float] = deque(maxlen=LATENCY_SAMPLES)
        self._ttfbs: deque[float] = deque(maxlen=LATENCY_SAMPLES)
        self._total = 0
        self._errors = 0
        self._streaming = 0
        self._tokens = {"input": 0, "output": 0, "cache_creation": 0, "cache_read": 0,
                        "thinking": 0}
        self._cost = 0.0
        self._pipeline: dict[str, Any] = {"handled": {}, "routes": {}, "chars_pruned": 0,
                                          "jev_calls": 0, "jev_input_tokens": 0,
                                          "stage_errors": 0}
        self._max_latency: float | None = None
        self._by_model: dict[str, _Bucket] = {}
        self._by_provider: dict[str, _Bucket] = {}
        self._by_virtual: dict[str, _Bucket] = {}
        self._jsonl_path = Path(self._obs.jsonl_path).expanduser() if self._obs.jsonl_path else None
        self.label: str | None = None  # set via POST /bench/label; stamped on new records

    def set_label(self, label: str | None) -> None:
        """Tag every following request with `label` (e.g. "baseline/T3"); None clears it."""
        self.label = label or None

    # -- recording -------------------------------------------------------------------------

    def record(self, rec: RequestRecord) -> None:
        """Price, aggregate, persist and log one finished request. Never raises."""
        try:
            if rec.label is None:
                rec.label = self.label
            rec.estimated_cost_usd = self._estimate_cost(rec)
            is_error = _is_error(rec)
            line = rec.model_dump_json()
            with self._lock:
                self._aggregate(rec, is_error)
                self._recent.append(rec.model_dump())
                self._write_jsonl(line)
            self._log(rec, is_error)
        except Exception:
            logger.warning("recorder failed to record request", exc_info=True)

    def _find_price(self, rec: RequestRecord) -> Price | None:
        pricing = self.settings.pricing
        if not rec.upstream_model:
            return None
        if rec.provider:
            price = pricing.get(f"{rec.provider}/{rec.upstream_model}")
            if price is not None:
                return price
        return pricing.get(rec.upstream_model)

    def _estimate_cost(self, rec: RequestRecord) -> float | None:
        """USD cost from configured pricing; None without a price or without usage.

        OpenAI-style ``prompt_tokens`` already include cached tokens, so for providers using
        the openai protocol the cached part is billed at the cache-read price only.
        """
        price = self._find_price(rec)
        u = rec.usage
        if price is None or all(
            v is None
            for v in (
                u.input_tokens,
                u.output_tokens,
                u.cache_creation_input_tokens,
                u.cache_read_input_tokens,
            )
        ):
            return None
        cache_read = u.cache_read_input_tokens or 0
        uncached_input = u.input_tokens or 0
        provider = self.settings.provider(rec.provider) if rec.provider else None
        if provider is not None and provider.protocol == "openai":
            uncached_input = max(0, uncached_input - cache_read)
        cache_write_price = price.cache_write if price.cache_write is not None else price.input
        cache_read_price = price.cache_read if price.cache_read is not None else price.input
        cost = (
            uncached_input * price.input
            + ((u.output_tokens or 0) + (u.thinking_tokens or 0)) * price.output
            + (u.cache_creation_input_tokens or 0) * cache_write_price
            + cache_read * cache_read_price
        ) / 1_000_000
        return round(cost, 8)

    def _aggregate(self, rec: RequestRecord, is_error: bool) -> None:
        """Update running totals. Caller holds the lock."""
        self._total += 1
        self._errors += int(is_error)
        self._streaming += int(rec.stream)
        u = rec.usage
        self._tokens["input"] += u.input_tokens or 0
        self._tokens["output"] += u.output_tokens or 0
        self._tokens["cache_creation"] += u.cache_creation_input_tokens or 0
        self._tokens["cache_read"] += u.cache_read_input_tokens or 0
        self._tokens["thinking"] += u.thinking_tokens or 0
        self._cost += rec.estimated_cost_usd or 0.0
        self._aggregate_pipeline(rec)
        if rec.latency_ms is not None:
            self._latencies.append(rec.latency_ms)
            if self._max_latency is None or rec.latency_ms > self._max_latency:
                self._max_latency = rec.latency_ms
        if rec.ttfb_ms is not None:
            self._ttfbs.append(rec.ttfb_ms)
        provider = rec.provider or "unknown"
        model = rec.upstream_model or rec.requested_model or "unknown"
        self._by_model.setdefault(f"{provider}/{model}", _Bucket()).add(rec, is_error)
        self._by_provider.setdefault(provider, _Bucket()).add(rec, is_error)
        if rec.virtual_model:
            self._by_virtual.setdefault(rec.virtual_model, _Bucket()).add(rec, is_error)

    def _aggregate_pipeline(self, rec: RequestRecord) -> None:
        p, notes = self._pipeline, rec.pipeline or {}
        if rec.handled_by:
            key = f"{rec.handled_by}:{notes.get('fast_path', '')}".rstrip(":")
            p["handled"][key] = p["handled"].get(key, 0) + 1
        router = notes.get("router") or {}
        if router.get("decision"):
            p["routes"][router["decision"]] = p["routes"].get(router["decision"], 0) + 1
        if router.get("jev_ms") is not None:
            p["jev_calls"] += 1
            p["jev_input_tokens"] += router.get("jev_input_tokens") or 0
        p["chars_pruned"] += (notes.get("pruner") or {}).get("chars_removed") or 0
        p["stage_errors"] += len(notes.get("stage_errors") or [])

    def _write_jsonl(self, line: str) -> None:
        """Append one JSON line to the sink file. Caller holds the lock."""
        if self._jsonl_path is None:
            return
        try:
            self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self._jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError as exc:
            logger.warning("could not write request log %s: %s", self._jsonl_path, exc)

    def _log(self, rec: RequestRecord, is_error: bool) -> None:
        u = rec.usage
        meta = {
            "event": "request",
            "request_id": rec.request_id,
            "ingress": rec.ingress,
            "endpoint": rec.endpoint,
            "requested_model": rec.requested_model,
            "virtual_model": rec.virtual_model,
            "provider": rec.provider,
            "upstream_model": rec.upstream_model,
            "status_code": rec.status_code,
            "stream": rec.stream,
            "latency_ms": rec.latency_ms,
            "ttfb_ms": rec.ttfb_ms,
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "cache_creation_input_tokens": u.cache_creation_input_tokens,
            "cache_read_input_tokens": u.cache_read_input_tokens,
            "thinking_tokens": u.thinking_tokens,
            "stop_reason": rec.stop_reason,
            "message_count": rec.message_count,
            "tool_count": rec.tool_count,
            "request_bytes": rec.request_bytes,
            "response_bytes": rec.response_bytes,
            "error_type": rec.error_type,
            "error_message": rec.error_message,
            "estimated_cost_usd": rec.estimated_cost_usd,
            "routed_by": rec.routed_by,
            "handled_by": rec.handled_by,
            "pipeline": rec.pipeline or None,
        }
        parts = [
            rec.request_id,
            f"{rec.ingress}→{rec.provider or '-'}",
            rec.upstream_model or rec.requested_model or "-",
            str(rec.status_code if rec.status_code is not None else "-"),
            "stream" if rec.stream else "json",
            f"{rec.latency_ms:.0f}ms" if rec.latency_ms is not None else "-ms",
        ]
        for label, value in (
            ("in", u.input_tokens),
            ("out", u.output_tokens),
            ("cache_w", u.cache_creation_input_tokens),
            ("cache_r", u.cache_read_input_tokens),
            ("think", u.thinking_tokens),
        ):
            if value:
                parts.append(f"{label}={value}")
        if rec.estimated_cost_usd is not None:
            parts.append(f"${rec.estimated_cost_usd:.4f}")
        if is_error:
            parts.append(f"error={rec.error_type or 'http'}")
        if rec.handled_by:
            parts.append(f"handled_by={rec.handled_by}")
        if rec.routed_by:
            parts.append(f"routed_by={rec.routed_by}")
        decision = (rec.pipeline.get("router") or {}).get("decision")
        if decision:
            parts.append(f"route={decision}")
        pruned = rec.pipeline.get("pruner") or {}
        if pruned.get("chars_removed"):
            parts.append(f"pruned={pruned['chars_removed']}ch")
        logger.info(" ".join(parts), extra={"inferno": meta, PRETTY_EXTRAS_ATTR: False})

    # -- queries ---------------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        """Aggregate statistics since start (percentiles over the last samples)."""
        with self._lock:
            latencies = sorted(self._latencies)
            ttfbs = sorted(self._ttfbs)
            return {
                "uptime_s": round(time.monotonic() - self._started, 1),
                "total_requests": self._total,
                "errors": self._errors,
                "error_rate": round(self._errors / self._total, 4) if self._total else 0.0,
                "streaming_requests": self._streaming,
                "tokens": dict(self._tokens),
                "estimated_cost_usd": round(self._cost, 6),
                "latency_ms": {
                    "p50": _percentile(latencies, 50),
                    "p95": _percentile(latencies, 95),
                    "max": round(self._max_latency, 1) if self._max_latency is not None else None,
                },
                "ttfb_ms": {"p50": _percentile(ttfbs, 50), "p95": _percentile(ttfbs, 95)},
                "by_model": {k: b.as_dict() for k, b in self._by_model.items()},
                "by_provider": {k: b.as_dict() for k, b in self._by_provider.items()},
                "by_virtual_model": {k: b.as_dict() for k, b in self._by_virtual.items()},
                "pipeline": json.loads(json.dumps(self._pipeline)),
            }

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Up to ``limit`` most recent records, newest first."""
        with self._lock:
            items = list(self._recent)
        items.reverse()
        return items[: max(0, limit)]

    # -- debug capture ---------------------------------------------------------------------

    def capture(self, request_id: str, kind: str, headers: dict[str, str], body: bytes) -> None:
        """Write redacted headers + body to ``<capture_dir>/<request_id>.<kind>.json``.

        No-op unless ``observability.capture_bodies`` is enabled. Never raises.
        """
        if not self._obs.capture_bodies:
            return
        try:
            directory = Path(self._obs.capture_dir).expanduser()
            directory.mkdir(parents=True, exist_ok=True)
            name = f"{_UNSAFE_FILENAME.sub('_', request_id)}.{_UNSAFE_FILENAME.sub('_', kind)}.json"
            payload = {
                "headers": redact_headers(headers),
                "body": redact_json_body(body).decode("utf-8", errors="replace"),
            }
            (directory / name).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            logger.warning("body capture failed for %s", request_id, exc_info=True)
