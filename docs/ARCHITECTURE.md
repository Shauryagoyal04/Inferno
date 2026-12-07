# Architecture and roadmap

## Principle

The agent harness stays theirs. Inferno owns the model choice. Within one agent step, several
models may cooperate: decision models (Jev) make the small choices and generative LLMs write only
what has to be written. The agent always gets back one normal response in its own protocol.

## Request path

1. **Ingress** (Anthropic or OpenAI protocol) builds a `ProxyRequest` from the original bytes.
2. **Registry** resolves the model name (`auto`, `fast`, `smart`, `provider/model`) to a `Target`.
3. **Pipeline** runs its stages over a `StepContext`. A stage can change the target or body, or
   answer the step itself (`Handled`). Empty in v0.1.
4. **Provider adapter** builds the upstream request (URL, auth, headers).
5. **Forwarder** sends it, relays the response raw (SSE included), and records one `RequestRecord`.

## Pipeline stages

All stages are opt-in (`pipeline.stages` in `config/inferno.yaml`) and act only on the virtual
models listed in their `from_models`; explicit `provider/model` requests and Claude Code's
pass-through traffic are never touched. A stage that raises is skipped and the request goes on
(`pipeline.stage_errors` in the record). Every decision is recorded as metadata in
`RequestRecord.pipeline`, summed in `/stats` → `pipeline`, and shown on the log line.

Recommended order: `[no_llm_fast_path, context_pruner, jev_router]`. Answer what needs no model,
then shrink the request, then choose the model for what is left.

| Stage | Uses | What it does | Saves |
|---|---|---|---|
| `no_llm_fast_path` | no model | Session-title calls (tool-less, "title generator" system prompt) get a title made from the user's first line, as a valid JSON or SSE reply in the agent's protocol | one model call per session (~10 s and one request of a 20/day free quota on Gemini 3) |
| `context_pruner` | Cloudflare reranker → Jev `score` → rules | Tool outputs older than the newest `keep_recent` and longer than `min_chars` are scored against the task; low scorers keep only head + tail and a marker | input tokens on every later step |
| `jev_router` | rules, then Jev `choice` + `predicate` | Per tool step: first step keeps; a failed tool result goes to `strong`; requests too big for `fast` keep; otherwise Jev classifies the step (inspect / edit / diagnose / answer) and easy, confident steps go to `fast` | latency and strong-model quota on easy steps |
| `side_call_router` | rules | Tool-less side calls on auto/smart go to `fast` | (older, simpler version of the fast path) |

Design rules the stages follow:

- **Fail open.** No key, timeout, HTTP error or Jev refusal means "keep what the agent asked for".
  Service timeouts are short (Jev 2 s, reranker 3 s).
- **Cache-stable pruning.** Providers cache the longest unchanged prefix. The pruner decides each
  output once, when it first ages past `keep_recent`, and replays the same bytes afterwards. Only
  the last few messages of a request can change from one step to the next.
- **Small Jev state.** Jev gets a compact JSON state (task, latest instruction, step count, last
  tool output excerpt), never the transcript. It is billed per input token and has ~32k context.
- **Free rules first.** The router calls Jev only when no rule decided, so many steps cost nothing.
- **No content stored.** Notes hold labels and numbers only.

Services (`services:` in config):

| Service | API | Key |
|---|---|---|
| Jev (TypeSafe AI) via Vercel AI Gateway | `POST https://ai-gateway.vercel.sh/v1/decisions`, questions of type choice / predicate / score; zero data retention on | `AI_GATEWAY_API_KEY` |
| Cloudflare Workers AI `@cf/baai/bge-reranker-base` | `POST /accounts/{id}/ai/run/{model}` with `query` + `contexts` → `{id, score}` | `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` |

Both clients are built on mocks and have not yet been called live: check the response shapes the
first time keys are added.

Still planned: Jev verifier + escalation (needs buffered responses, deferred), quota-aware
fallback across providers (429 → next provider), OpenAI↔Anthropic translation.

## Known constraints

- Switching models mid-conversation breaks prompt caching. Route per step and measure the result.
- Jev has a context limit of about 32k tokens and is weak at reasoning across many records, so feed
  it a state summary, not the raw transcript.
- Errors pile up over long tasks, so confidence gating and escalation are required, not optional.
- Free tiers have daily caps and may train on prompts. Don't send private code through them.
- Claude subscription logins only cover Claude models in Claude Code: pass-through only.
