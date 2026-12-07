"""The request-forwarding engine shared by every ingress.

One call to `Forwarder.handle` = one agent request: resolve target, (maybe) rewrite the model
field, run the pipeline, build the upstream request via the provider adapter, send it, relay the
response (raw stream or buffered), and record exactly one RequestRecord.
"""

from __future__ import annotations

import hmac
import json
import time
from collections.abc import Iterable

import httpx
from starlette.responses import Response, StreamingResponse

from inferno.config import Settings
from inferno.models import ProxyRequest, RequestRecord, Target
from inferno.observability.logs import logger, redact_headers
from inferno.observability.recorder import Recorder
from inferno.observability.usage import SSETap, extract_json_usage, summarize_request
from inferno.pipeline.base import Handled, Pipeline, StepContext
from inferno.providers.base import ProviderAdapter
from inferno.providers.common import MissingCredentials, error_payload, response_headers
from inferno.registry import ModelRegistry, ResolutionError
from inferno.streaming import relay


class ProxyError(Exception):
    """An Inferno-originated failure, returned in the ingress protocol's error format."""

    def __init__(self, status: int, message: str, error_type: str, code: str = "inferno_error"):
        super().__init__(message)
        self.status = status
        self.message = message
        self.error_type = error_type
        self.code = code


def rewrite_model(body: bytes, model: str) -> bytes:
    """Change only the top-level `model` field (SPEC hard rule 1)."""
    obj = json.loads(body)
    obj["model"] = model
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _encode_headers(pairs: Iterable[tuple[str, str]]) -> list[tuple[bytes, bytes]]:
    return [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in pairs]


def _is_sse(response: httpx.Response) -> bool:
    return response.headers.get("content-type", "").lower().startswith("text/event-stream")


def _apply_quirks(adapter: ProviderAdapter, body: bytes) -> bytes:
    """Run the provider's compatibility quirks over the outgoing body (see providers/quirks.py)."""
    for quirk in adapter.quirks:
        try:
            patched = quirk.patch_request(body)
        except Exception:  # noqa: BLE001 - a broken quirk must not break forwarding
            logger.exception("quirk %s failed; sending body unpatched", quirk.name)
            continue
        if patched is not None:
            body = patched
    return body


class _FanoutTap:
    """Feeds each relayed chunk to the usage tap and to any quirk stream observers."""

    def __init__(self, primary: SSETap, others: list) -> None:
        self.primary = primary
        self.others = others

    def feed(self, chunk: bytes) -> None:
        self.primary.feed(chunk)
        for other in self.others:
            try:
                other.feed(chunk)
            except Exception:  # noqa: BLE001
                logger.exception("quirk stream observer failed")


class Forwarder:
    """Owns routing, adapters, the pipeline, the recorder and the upstream HTTP client."""

    def __init__(
        self,
        settings: Settings,
        registry: ModelRegistry,
        adapters: dict[str, ProviderAdapter],
        pipeline: Pipeline,
        recorder: Recorder,
        client: httpx.AsyncClient,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.adapters = adapters
        self.pipeline = pipeline
        self.recorder = recorder
        self.client = client

    async def handle(self, req: ProxyRequest) -> Response:
        """Serve one agent request. Never raises; always records exactly one RequestRecord."""
        record = self._new_record(req)
        started = time.perf_counter()
        try:
            return await self._forward(req, record, started)
        except ProxyError as err:
            return self._error_response(req, record, started, err)
        except Exception:  # noqa: BLE001 - last resort: the agent gets a protocol-shaped 500
            logger.exception("unhandled error while forwarding request %s", req.request_id)
            err = ProxyError(500, "internal Inferno error (see proxy logs)", "internal_error")
            return self._error_response(req, record, started, err)

    # -- main flow -------------------------------------------------------------------------

    async def _forward(self, req: ProxyRequest, record: RequestRecord, started: float) -> Response:
        target = self._resolve(req)
        self._apply_target(record, target)
        ctx = StepContext(request=req, target=target, body=self._initial_body(req, target))
        outcome = await self.pipeline.run(ctx)
        record.pipeline = {k: v for k, v in ctx.notes.items()
                           if k not in ("routed_by", "handled_by")}
        if isinstance(outcome, Handled):
            record.handled_by = ctx.notes.get("handled_by")
            return self._handled_response(req, record, started, outcome)

        target = ctx.target
        self._apply_target(record, target)
        record.routed_by = ctx.notes.get("routed_by")
        adapter = self._adapter(target)
        self._check_local_token(req, adapter)
        body = _apply_quirks(adapter, ctx.body)
        try:
            upstream_req = adapter.build_request(self.client, req, target, body)
        except MissingCredentials as exc:
            raise ProxyError(401, exc.message, "missing_credentials", "missing_api_key") from exc
        self.recorder.capture(req.request_id, "request", redact_headers(req.headers), body)

        send_started = time.perf_counter()
        response = await self._send(upstream_req)
        record.status_code = response.status_code
        if response.status_code >= 400:
            record.error_type = f"upstream_{response.status_code}"
        headers = self._inferno_headers(req, target, response.headers.multi_items())
        args = (response, headers, record, target.protocol, started, send_started, adapter)
        if _is_sse(response):
            return self._stream_response(*args)
        return await self._buffered_response(*args)

    def _resolve(self, req: ProxyRequest) -> Target:
        model = req.model if isinstance(req.model, str) else None
        try:
            return self.registry.resolve(req.ingress, model)
        except ResolutionError as exc:
            raise ProxyError(400, exc.message, "resolution_error", "model_not_found") from exc

    @staticmethod
    def _initial_body(req: ProxyRequest, target: Target) -> bytes:
        """Original bytes, unless the model name must change (the one allowed rewrite)."""
        if req.json is None or not target.model or target.model == req.model:
            return req.body
        return rewrite_model(req.body, target.model)

    def _adapter(self, target: Target) -> ProviderAdapter:
        adapter = self.adapters.get(target.provider)
        if adapter is None:
            raise ProxyError(400, f"unknown provider {target.provider!r}", "unknown_provider")
        return adapter

    def _check_local_token(self, req: ProxyRequest, adapter: ProviderAdapter) -> None:
        """Enforce server.local_token, only for providers whose key Inferno injects."""
        token = self.settings.server.local_token
        if not token or adapter.config.auth != "inject":
            return
        bearer = req.headers.get("authorization", "")
        presented = bearer[7:] if bearer.lower().startswith("bearer ") else ""
        candidates = (presented, req.headers.get("x-api-key", ""))
        if not any(c and hmac.compare_digest(c, token) for c in candidates):
            raise ProxyError(
                401,
                "invalid or missing Inferno local token (send it as the API key)",
                "unauthorized",
                "invalid_api_key",
            )

    async def _send(self, upstream_req: httpx.Request) -> httpx.Response:
        try:
            return await self.client.send(upstream_req, stream=True)
        except httpx.TimeoutException as exc:
            raise ProxyError(
                504, f"upstream timeout: {type(exc).__name__}", "upstream_timeout"
            ) from exc
        except httpx.ConnectError as exc:
            raise ProxyError(
                502, f"cannot connect to upstream: {exc}", "upstream_connect_error"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProxyError(
                502, f"upstream request failed: {type(exc).__name__}", "upstream_error"
            ) from exc

    # -- responses -------------------------------------------------------------------------

    def _stream_response(
        self,
        response: httpx.Response,
        headers: list[tuple[str, str]],
        record: RequestRecord,
        protocol: str,
        started: float,
        send_started: float,
        adapter: ProviderAdapter,
    ) -> StreamingResponse:
        tap = SSETap(protocol)
        observers = [o for q in adapter.quirks if (o := q.stream_observer()) is not None]

        def on_complete(ttfb_ms: float | None, total: int, error: str | None) -> None:
            record.ttfb_ms = ttfb_ms
            record.response_bytes = total
            try:
                record.usage, record.stop_reason = tap.finish()
            except Exception:  # noqa: BLE001 - analytics must not drop the record
                logger.exception("SSE usage parsing failed for %s", record.request_id)
            if error is not None:
                record.error_type = error
            elif tap.error_type:
                # HTTP 200 stream that ended with an in-band error event (e.g. overloaded_error).
                record.error_type = f"stream_{tap.error_type}"
            self._finish(record, started)

        out = StreamingResponse(
            relay(response, _FanoutTap(tap, observers), on_complete, started=send_started),
            status_code=response.status_code,
        )
        out.raw_headers.extend(_encode_headers(headers))
        return out

    async def _buffered_response(
        self,
        response: httpx.Response,
        headers: list[tuple[str, str]],
        record: RequestRecord,
        protocol: str,
        started: float,
        send_started: float,
        adapter: ProviderAdapter,
    ) -> Response:
        record.ttfb_ms = (time.perf_counter() - send_started) * 1000
        try:
            content = await response.aread()
        except httpx.TimeoutException as exc:
            raise ProxyError(
                504, "upstream timeout while reading body", "upstream_timeout"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProxyError(
                502, f"upstream body read failed: {type(exc).__name__}", "upstream_error"
            ) from exc
        finally:
            await response.aclose()
        record.response_bytes = len(content)
        if response.status_code < 400:
            record.usage, record.stop_reason = extract_json_usage(protocol, content)
            for quirk in adapter.quirks:
                quirk.observe_json(content)
        self.recorder.capture(record.request_id, "response", dict(response.headers), content)
        out = Response(content=content, status_code=response.status_code)
        out.raw_headers.extend(_encode_headers(headers))
        self._finish(record, started)
        return out

    def _handled_response(
        self, req: ProxyRequest, record: RequestRecord, started: float, handled: Handled
    ) -> Response:
        record.status_code = handled.status_code
        record.response_bytes = len(handled.body)
        record.provider = "inferno"  # no upstream call was made
        record.upstream_model = handled.model or record.handled_by
        record.ttfb_ms = (time.perf_counter() - started) * 1000
        out = Response(content=handled.body, status_code=handled.status_code)
        target = Target(record.provider, record.upstream_model or "", req.ingress)
        pairs = self._inferno_headers(req, target, handled.headers.items())
        out.raw_headers.extend(_encode_headers(pairs))
        self._finish(record, started)
        return out

    def _error_response(
        self, req: ProxyRequest, record: RequestRecord, started: float, err: ProxyError
    ) -> Response:
        record.status_code = err.status
        record.error_type = err.error_type
        record.error_message = err.message
        body = json.dumps(error_payload(req.ingress, err.message, err.code)).encode()
        record.response_bytes = len(body)
        out = Response(content=body, status_code=err.status, media_type="application/json")
        pairs = [("x-inferno-request-id", req.request_id)]
        if record.provider:
            pairs.append(("x-inferno-provider", record.provider))
        if record.upstream_model:
            pairs.append(("x-inferno-model", record.upstream_model))
        out.raw_headers.extend(_encode_headers(pairs))
        self._finish(record, started)
        return out

    @staticmethod
    def _inferno_headers(
        req: ProxyRequest, target: Target, upstream: Iterable[tuple[str, str]]
    ) -> list[tuple[str, str]]:
        own = {"x-inferno-request-id", "x-inferno-provider", "x-inferno-model"}
        pairs = [(k, v) for k, v in response_headers(upstream) if k.lower() not in own]
        pairs += [
            ("x-inferno-request-id", req.request_id),
            ("x-inferno-provider", target.provider),
            ("x-inferno-model", target.model),
        ]
        return pairs

    # -- records ---------------------------------------------------------------------------

    @staticmethod
    def _new_record(req: ProxyRequest) -> RequestRecord:
        summary = summarize_request(req.ingress, req.json)
        return RequestRecord(
            request_id=req.request_id,
            started_at=req.received_at,
            ingress=req.ingress,
            endpoint=req.path,
            requested_model=req.model if isinstance(req.model, str) else None,
            stream=req.stream,
            request_bytes=len(req.body),
            message_count=summary.get("message_count"),
            tool_count=summary.get("tool_count"),
            tool_names=summary.get("tool_names") or [],
        )

    @staticmethod
    def _apply_target(record: RequestRecord, target: Target) -> None:
        record.provider = target.provider
        record.upstream_model = target.model or None
        record.virtual_model = target.virtual_model

    def _finish(self, record: RequestRecord, started: float) -> None:
        record.latency_ms = (time.perf_counter() - started) * 1000
        try:
            self.recorder.record(record)
        except Exception:  # noqa: BLE001 - recording must never break a response
            logger.exception("failed to record request %s", record.request_id)
