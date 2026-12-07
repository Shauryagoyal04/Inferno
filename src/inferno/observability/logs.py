"""Logging setup and secret redaction.

All Inferno modules log through ``logging.getLogger("inferno")`` (or children). Structured
metadata is passed as ``extra={"inferno": {...}}``; the JSON formatter merges it into the line.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from inferno.config import ObservabilityConfig

logger = logging.getLogger("inferno")

REDACTED = "[REDACTED]"

_SENSITIVE_HEADERS = frozenset(
    {
        "authorization",
        "x-api-key",
        "api-key",
        "cookie",
        "set-cookie",
        "proxy-authorization",
        "x-goog-api-key",
    }
)
_SENSITIVE_HEADER_PARTS = ("token", "secret", "key")

# Normalized (lower-case, no "_"/"-") JSON key suffixes whose values are secrets. Suffix
# "token" (singular) catches access_token / id_token but not max_tokens / input_tokens.
_SENSITIVE_JSON_SUFFIXES = ("apikey", "token", "secret", "password", "authorization")

# Attribute set by the recorder to keep pretty lines short (its message already has the data).
PRETTY_EXTRAS_ATTR = "inferno_pretty_extras"

_HANDLER_MARK = "_inferno_handler"


class JsonFormatter(logging.Formatter):
    """One JSON object per line: ts, level, logger, msg, plus the ``inferno`` extra dict."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "inferno", None)
        if isinstance(extra, Mapping):
            for key, value in extra.items():
                payload.setdefault(str(key), value)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class PrettyFormatter(logging.Formatter):
    """Compact human line: ``HH:MM:SS LEVEL msg key=value ...``."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        line = f"{ts} {record.levelname:<7} {record.getMessage()}"
        extra = getattr(record, "inferno", None)
        if isinstance(extra, Mapping) and getattr(record, PRETTY_EXTRAS_ATTR, True):
            parts = [f"{k}={v}" for k, v in extra.items() if v is not None]
            if parts:
                line += " " + " ".join(parts)
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def setup_logging(cfg: ObservabilityConfig) -> None:
    """Configure the ``inferno`` logger to write to stderr in ``cfg.log_format``.

    Idempotent: a handler installed by a previous call is replaced, never duplicated.
    """
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    setattr(handler, _HANDLER_MARK, True)
    handler.setFormatter(JsonFormatter() if cfg.log_format == "json" else PrettyFormatter())
    logger.addHandler(handler)
    level = logging.getLevelName(str(cfg.log_level).upper())
    logger.setLevel(level if isinstance(level, int) else logging.INFO)


def _is_sensitive_header(name: str) -> bool:
    return name in _SENSITIVE_HEADERS or any(p in name for p in _SENSITIVE_HEADER_PARTS)


def redact_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Lower-case header names and replace secret-bearing values with ``[REDACTED]``."""
    out: dict[str, str] = {}
    for name, value in headers.items():
        key = str(name).lower()
        out[key] = REDACTED if _is_sensitive_header(key) else value
    return out


def _is_sensitive_json_key(key: str) -> bool:
    norm = key.lower().replace("_", "").replace("-", "")
    return norm.endswith(_SENSITIVE_JSON_SUFFIXES)


def _redact_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: REDACTED if isinstance(k, str) and _is_sensitive_json_key(k) else _redact_obj(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_redact_obj(v) for v in obj]
    return obj


def redact_json_body(body: bytes) -> bytes:
    """Redact secret-looking keys (api_key, token, secret, password, ...) in a JSON body.

    Non-JSON bodies are returned unchanged.
    """
    try:
        obj = json.loads(body)
    except (ValueError, TypeError):
        return body
    return json.dumps(_redact_obj(obj), ensure_ascii=False).encode("utf-8")
