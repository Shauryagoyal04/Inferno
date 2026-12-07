# Inferno (ModelBridge) — POC build spec

This is the contract every module is built against. Read it fully before coding.

## What it is

A local reverse proxy that sits between a coding agent and LLM providers.

```
Agent (OpenCode / Claude Code / any) ──▶ Inferno ──▶ Provider (Gemini, Groq, Cerebras, OpenRouter, Cloudflare, Anthropic…)
```

The agent sees a normal API. Inferno decides which provider + model serves each request.
In this POC the optimization pipeline is **empty** (pass-through). The point is a reliable,
observable, byte-faithful proxy, with clean extension points for later stages
(Jev decision stages, context pruning, verification, escalation).

## Hard rules

1. **Never re-serialize what we don't need to change.** Request bodies are forwarded as the
   original bytes. The one allowed rewrite: the `model` field when a virtual model or a
   `provider/model` alias is resolved. In that case parse JSON, change only `model`, dump
   with `json.dumps(obj, ensure_ascii=False, separators=(",", ":"))`.
   **Exception: provider quirks** (`providers/quirks.py`). A provider-specific fix may rewrite the
   outgoing body when a standard agent can't work with that provider otherwise. Example:
   `gemini_thought_signatures` puts back the Gemini 3 tool-call `thought_signature`s that
   OpenAI clients drop. It's auto-enabled for Gemini's endpoint, and other providers are never
   touched.
   **Exception: opt-in pipeline stages** (`pipeline.stages`, empty by default). `context_pruner`
   replaces the text of old tool outputs, and `no_llm_fast_path` answers a request without
   forwarding it. They act only on virtual models listed in their config.
2. **Streaming responses are relayed raw.** Upstream chunks are yielded to the client exactly as
   received. Analytics parse a *copy* of the chunks on the side (a "tap"). Never rebuild events.
3. **Never log secrets.** Headers `authorization`, `x-api-key`, `api-key`, `cookie`,
   `proxy-authorization`, `x-goog-api-key`, and anything containing `token`/`secret`/`key`
   in its name are redacted. Provider keys come from env vars and are never logged.
4. **Never persist conversation content by default.** Only metadata (counts, sizes, tool names,
   token usage, latency). Full body capture exists only behind `capture_bodies: true`.
5. **Unknown fields and headers pass through.** Do not validate request bodies with strict
   Pydantic models. Pydantic is only for our own config and records.
6. **Errors from upstream are returned as-is** (status code + body + content-type), so the agent
   sees the real provider error. Errors raised by Inferno itself (bad config, unknown provider,
   upstream unreachable/timeout) are returned in the *ingress protocol's* error format:
   - Anthropic: `{"type":"error","error":{"type":"api_error","message":"..."}}`
   - OpenAI: `{"error":{"message":"...","type":"inferno_error","code":"..."}}`
   Upstream connect failure → 502, upstream timeout → 504, unknown model/provider → 400.

## Python / stack

Python ≥ 3.11, FastAPI, httpx (async), Pydantic v2, PyYAML, uvicorn. Package lives in
`src/inferno`. Tests: pytest + pytest-asyncio (`asyncio_mode = auto`).

## Layout and ownership

```
src/inferno/
  __init__.py
  config.py              (shared, written)   Settings + YAML loading
  models.py              (shared, written)   ProxyRequest, Target, RequestRecord …
  registry.py            (core agent)        resolve model name -> Target
  app.py                 (core agent)        create_app(settings, transport=None) -> FastAPI
  main.py                (core agent)        CLI: `inferno serve [--config PATH] [--port N]`
  streaming.py           (core agent)        raw SSE relay with tap
  forwarder.py           (core agent)        the shared request-forwarding engine
  ingress/anthropic.py   (core agent)        Anthropic Messages endpoints
  ingress/openai.py      (core agent)        OpenAI-compatible endpoints
  providers/base.py      (shared, written)   ProviderAdapter ABC
  providers/anthropic.py (core agent)
  providers/openai_compat.py (core agent)
  providers/factory.py   (core agent)        build adapters from config
  pipeline/base.py       (shared, written)   Stage protocol, StepContext, Pipeline
  pipeline/passthrough.py (shared, written)  empty pipeline
  observability/usage.py    (obs agent)      usage extraction (JSON + SSE tap parsers)
  observability/recorder.py (obs agent)      Recorder: in-memory stats + JSONL sink
  observability/logs.py     (obs agent)      JSON logging + header/body redaction
  observability/routes.py   (obs agent)      /stats, /stats/recent, /healthz router
tests/                      (test agent)
```

## Endpoints

| Path | Ingress protocol | Notes |
|---|---|---|
| `POST /v1/messages` | anthropic | Claude Code default (`ANTHROPIC_BASE_URL=http://localhost:8787`) |
| `POST /v1/messages/count_tokens` | anthropic | forwarded |
| `POST /anthropic/v1/messages` (+ `/count_tokens`) | anthropic | explicit prefix alias |
| `POST /openai/v1/chat/completions` | openai | OpenCode / any OpenAI-compatible agent (`baseURL=http://localhost:8787/openai/v1`) |
| `GET /openai/v1/models` | openai | lists virtual models + configured aliases, OpenAI list format |
| `GET /healthz`, `GET /stats`, `GET /stats/recent?limit=N` | — | observability |

Any other `/v1/*` path (GET/POST/…) is forwarded verbatim to the default Anthropic provider
(Claude Code calls extra endpoints; never 404 them).

## Model resolution (registry)

Given the ingress protocol and the request's `model` string:

1. If `model` is a configured **virtual model** (e.g. `auto`, `fast`, `smart`, also accepted with
   prefix `inferno/`), map to its `Target(provider, model)` from config.
2. Else if `model` has the form `<provider_name>/<rest>` and `<provider_name>` is a configured
   provider, target that provider with upstream model `<rest>` (rest may itself contain `/`,
   e.g. `openrouter/meta-llama/llama-3.3-70b-instruct:free`).
3. Else target the ingress's default provider (`defaults.anthropic` / `defaults.openai` in config)
   with the model unchanged.

A Target whose provider protocol differs from the ingress protocol is an error in this POC
(400, message "cross-protocol translation not implemented yet"). Translation is a later milestone.

## Auth

Each provider has `auth`:
- `passthrough`: forward the client's own auth headers unchanged (`authorization`, `x-api-key`).
  Used for Anthropic so Claude Code subscription/OAuth login keeps working.
- `inject`: drop client auth headers; set the provider's key from env var `api_key_env`.
  OpenAI-compat → `Authorization: Bearer <key>`. Anthropic → `x-api-key: <key>`.

Optional inbound protection: if `server.local_token` is set, requests must present it as
`Authorization: Bearer <token>` or `x-api-key: <token>` — only enforced for providers with
`auth: inject` (passthrough must keep the client's real credential).

## Header handling

Forward request headers except hop-by-hop (`connection`, `keep-alive`, `proxy-*`, `te`,
`trailer`, `transfer-encoding`, `upgrade`), `host`, `content-length`, and `accept-encoding`
(we always send `accept-encoding: identity` upstream so the tap can parse). Anthropic headers
`anthropic-version`, `anthropic-beta`, and all `x-*`/`anthropic-*` pass through untouched.
Response headers: forward all except hop-by-hop, `content-length`, `content-encoding`.
Add `x-inferno-request-id`, `x-inferno-provider`, `x-inferno-model` to responses.

## Pipeline (extension point)

See `pipeline/base.py`. The forwarder builds a `StepContext`, runs `pipeline.run(ctx)`.
A stage may mutate the target/body or return a `Handled` response directly (future: a stage that
answers a step itself). In the POC the pipeline has zero stages → always `Forward`.

## Observability

Every request produces exactly one `RequestRecord` (see `models.py`), finalized when the
response completes — for streams, when the stream ends, errors, or the client disconnects.
The forwarder calls `recorder.record(record)`. Usage tokens come from:
- non-stream JSON: `usage` object in body
- Anthropic SSE: `message_start.message.usage` (input, cache_*) + `message_delta.usage` (output)
- OpenAI SSE: final chunk with `usage` (forwarder adds `stream_options.include_usage=true`?
  NO — that would modify the body. Only parse it if present.)

`/stats` returns aggregates: totals, input/output/cache tokens, error rate, latency p50/p95,
TTFB p50, per-model and per-provider breakdowns, estimated cost where `pricing` is configured.

## Config file (YAML) — see `config/inferno.example.yaml`
