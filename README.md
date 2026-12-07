# Inferno

Inferno (working name ModelBridge) is a local proxy that sits between your coding agent and LLM
providers. The agent keeps its own harness. Inferno decides which model serves each step, and
records what every call costs in tokens and time.

```
OpenCode / Claude Code / any agent
            │   (thinks it is talking to one normal model: "auto")
            ▼
   Inferno  http://127.0.0.1:8787
   ├─ ingress: Anthropic Messages  (/v1/messages)
   ├─ ingress: OpenAI-compatible   (/openai/v1/chat/completions)
   ├─ model registry: auto / fast / smart  →  provider + real model
   ├─ step pipeline: opt-in stages (no-LLM fast path, context pruner, Jev router)
   ├─ provider adapters: Anthropic, Gemini, Groq, Cerebras, OpenRouter, Cloudflare
   └─ observability: per-request JSON logs, /stats, ~/.inferno/requests.jsonl
            │
            ▼
   Upstream providers (free tiers)
```

## Status

**Paused (2026-12-07).** The proxy and the pipeline are built and tested (139 tests). Live
benchmarking is blocked by free-tier limits (Gemini 20 requests/day, Jev needs a card on Vercel).
What works, what is blocked and where to start again: [docs/STATUS.md](docs/STATUS.md).

Built:
- Byte-faithful pass-through for Anthropic Messages and OpenAI chat completions, streaming and non-streaming
- Raw SSE relay (no buffering, no re-encoding) with a side "tap" that reads token usage
- Virtual models (`auto`, `fast`, `smart`) and `provider/model` aliases
- Pluggable provider adapters and an auth mode per provider (pass-through or injected key)
- Request-level logs and stats (tokens, cache tokens, latency, time to first byte, errors, cost when priced)
- A step pipeline, empty by default. Opt-in stages: `no_llm_fast_path` (titles answered with no
  model), `context_pruner` (Cloudflare reranker / Jev / rules trim stale tool output, cache-stable),
  `jev_router` (rules + Jev pick a fast or strong model per step). See
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#pipeline-stages).

Planned next: Jev verifier + escalation, quota-aware fallback, and OpenAI↔Anthropic translation.

## Setup (macOS)

```bash
cd ~/Developer/Practice/inferno
brew install uv            # if you don't have it: fast Python env + package manager
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"

cp .env.example .env                              # then paste your free API keys
cp config/inferno.example.yaml config/inferno.yaml
```

## Run

```bash
inferno serve                       # uses config/inferno.yaml + .env
inferno serve --port 9000           # other port
```

### Turn on the optimization pipeline

The pipeline is empty by default (pure pass-through). Enable stages in `config/inferno.yaml`:

```yaml
pipeline:
  stages: [no_llm_fast_path, context_pruner, jev_router]
```

| Stage | Needs |
|---|---|
| `no_llm_fast_path` | nothing |
| `context_pruner` | nothing (rules); better with `CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_API_TOKEN` (reranker) or `AI_GATEWAY_API_KEY` (Jev) |
| `jev_router` | `AI_GATEWAY_API_KEY` (Jev via Vercel AI Gateway; Vercel requires a card on file). Without it every step keeps the requested model |

The startup banner lists the active stages and whether each service has its key. Decisions show
on each log line (`handled_by=`, `route=`, `pruned=`), in `/stats/recent` (`pipeline`), and as
totals in `/stats` → `pipeline`.

### Try it without any API key (mock upstream)

```bash
python scripts/mock_upstream.py --port 9999 &
MOCK_API_KEY=anything inferno serve --config config/inferno.mock.yaml
curl -s localhost:8787/openai/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"hi"}]}'
curl -s localhost:8787/stats | python -m json.tool
```

### Connect OpenCode

Add to `~/.config/opencode/opencode.json` (or `opencode.json` in a project):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "inferno": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Inferno",
      "options": { "baseURL": "http://127.0.0.1:8787/openai/v1", "apiKey": "local" },
      "models": {
        "auto":  { "name": "Inferno auto" },
        "fast":  { "name": "Inferno fast" },
        "smart": { "name": "Inferno smart" }
      }
    }
  },
  "model": "inferno/auto"
}
```

Then run `opencode` and pick `inferno/auto` with `/models`.

### Connect Claude Code (pass-through)

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8787 claude
```

Don't set `ANTHROPIC_AUTH_TOKEN` or `ANTHROPIC_API_KEY`. Inferno forwards Claude Code's own login
unchanged. A Claude subscription only covers Claude models in Claude Code, so Inferno never
routes this traffic to other providers.

## Observability

- Terminal: one line per request (provider, model, status, latency, tokens)
- `GET /stats`: totals, error rate, p50/p95 latency, time to first byte, per model/provider/virtual model
- `GET /stats/recent?limit=20`: latest request records
- `~/.inferno/requests.jsonl`: metadata only. Conversation content is never stored, unless you
  turn on `capture_bodies` for debugging (secrets are redacted).

## Benchmarks

`bench/` holds a fixed suite of 7 coding tasks (chat, explain, run command, feature, write tests,
bug fix, multi-file refactor), each with an automatic pass/fail check. Every task runs in a fresh
copy of the target repo, and Inferno labels each task's model calls so its tokens and latency can
be measured.

```bash
inferno serve                                   # terminal 1
python bench/run.py --run baseline              # terminal 2: all tasks (default repo: hava_badlo)
python bench/run.py --run baseline --tasks T3   # one task
python bench/report.py baseline sidecall        # compare runs
python bench/run.py --run x --inferno http://127.0.0.1:8788   # measure another Inferno instance
```

Each task runs in `~/.inferno/bench/<run>/<task>/` with its own copy-on-write `node_modules`, so the
target repo is never modified. Results (pass/fail, calls, input/cached/output/thinking tokens, wall
time, 429s, routed calls) go to `~/.inferno/bench/results.jsonl`.

To test an optimization, enable its stage in `config/inferno.yaml` under `pipeline.stages`,
restart Inferno, run the suite under a new run name, and compare.

## Tests

```bash
pytest -q
```

## Layout

```
src/inferno/
  app.py, main.py          app factory and CLI
  forwarder.py, streaming.py
  registry.py              virtual models and aliases → targets
  ingress/                 anthropic.py, openai.py
  providers/               base.py, anthropic.py, openai_compat.py, factory.py, quirks.py
  pipeline/                base.py (stage interface), conversation.py (protocol-agnostic view),
                           fast_path.py, pruner.py, jev_router.py, side_calls.py, synth.py
  services/                jev.py (Jev decisions API), cloudflare.py (Workers AI reranker)
  observability/           usage.py, recorder.py, logs.py, routes.py
config/                    example, mock configs
scripts/mock_upstream.py   fake Anthropic + OpenAI server for local testing
bench/                     benchmark tasks, runner, report
docs/SPEC.md, docs/ARCHITECTURE.md, docs/STATUS.md
```
