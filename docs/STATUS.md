# Project status: paused (2026-12-07)

Inferno works as a pass-through proxy, and its optimization pipeline is built and tested on
mocks. Benchmarking and live testing of the Jev router are paused because of free-tier limits.
This page records what works, what is blocked, and where to start again.

## What works

| Area | State |
|---|---|
| Proxy (OpenAI + Anthropic ingress, streaming, virtual models, observability) | Works; 139 tests pass on macOS |
| Gemini 3 `thought_signature` quirk | Works with OpenCode in a real run |
| `no_llm_fast_path` stage | Tested on mocks and on a live server against the mock upstream |
| `context_pruner` stage | Tested on mocks; the Cloudflare reranker was called live and ranks correctly |
| `jev_router` stage | Tested on mocks; Jev itself not yet called live (see below) |
| Bench harness (`bench/`) | Fixed and verified against real OpenCode 1.19.6, vitest 2.1.8 and `tsc` |

## Why it is paused

| Blocker | Detail | Way out |
|---|---|---|
| Gemini free quota | `gemini-3-flash` (virtual model `auto`): 20 requests per day per project. One bench task uses 5-20 calls, a full suite ~100+. | Paid Gemini key, or map `auto` to a model with a larger free quota |
| Jev needs a card | Vercel AI Gateway returns 403 `customer_verification_required` until a credit card is on the account, even for free credit. The key itself is valid. | Add a card on Vercel, or a direct TypeSafe key (console.typesafe.ai, unverified), or another decider (below) |
| `smart` model retired | `gemini-2.5-pro` (and 2.5-flash / flash-lite) return "no longer available to new users" | Map `smart` to e.g. `gemini-3.8-flash` (answered a probe) |
| Groq `fast` is small | Free tier: 8,000 tokens per minute; one OpenCode step sends ~12k tokens | `jev_router.fast_max_request_bytes` keeps big steps off `fast`; or point `fast` at a provider with higher limits |

## Live checks done (2026-12-07)

- **Cloudflare `@cf/baai/bge-reranker-base`**: HTTP 200 in ~0.8 s, ~0.02 neurons per call (free
  tier: 10k/day). Response shape matches `services/cloudflare.py`. Scores for the task "add
  aqiCategory to air.ts": the relevant source file 0.54-0.62, file listing 0.0004, test log and git
  log 0.0. The pruner's `keep_threshold` was lowered from 0.5 to 0.1 on this evidence.
- **Jev**: key valid (`/v1/models` 200); `/v1/decisions` 403 as above. Jev is not in this
  Cloudflare account's Workers AI catalog.
- **Possible Jev replacements for `jev_router`** (not built):
  - Cloudflare `@cf/meta/llama-3.3-70b-instruct-fp8-fast` with a JSON prompt: classified both test
    steps correctly, 1.2-2.7 s and ~12 neurons per call (~800 decisions/day free).
  - Cloudflare `granite-4.0-h-micro`: returned no usable answer.
  - Groq `gpt-oss-20b`: tried to call the agent's tools instead of answering.
  - Local open models (not tried): zero-shot NLI classifiers (e.g. DeBERTa-v3 zeroshot), GLiClass,
    RouteLLM, Arch-Router-1.5B, NVIDIA prompt-task-and-complexity-classifier. These would add no
    network latency, but need `torch` and testing on real agent steps.
  The clean way in is a swappable decider (`decider: jev | cloudflare_llm | local`) behind the
  router's existing `Decision` object.

## Bench harness fixes (made while verifying it on macOS)

1. **OpenCode ran in the wrong directory.** OpenCode takes its project folder from `$PWD`, not
   the process cwd, so every task ran against the folder `bench/run.py` was started from.
   `opencode run` now gets `--dir <copy>` and `PWD=<copy>`.
2. **Copies wrote into the original repo.** `node_modules` was a symlink, so vitest's cache (and
   any `npm install` by the agent) changed the source repo. Each copy now gets a copy-on-write
   clone (`cp -c` on APFS, `--reflink` on Linux).
3. **Re-runs double counted.** Results summed every attempt with the same label; now only calls
   since the task started count. A `rate_limited` (429) column was added.
4. **Gemini thinking tokens were invisible.** Gemini leaves them out of `completion_tokens`;
   Inferno now records `thinking_tokens` = total - prompt - completion (in usage, `/stats`, cost,
   logs and the bench report).
5. `run.py` finds `opencode` in `~/.opencode/bin`, and `--inferno URL` also points OpenCode at that
   Inferno (via `OPENCODE_CONFIG_CONTENT`).

The task checks were verified both ways: T3/T5/T6 fail on the pristine repo and pass with a
known-correct fix. Smoke runs: T0 passed (1 call), T2 passed (7 calls, 3 of them 429-retried).

## Where to start again

1. Unblock a model quota (Gemini paid key, or remap `auto`/`smart`).
2. Run the baseline: `python bench/run.py --run baseline`, then the same with
   `pipeline.stages: [no_llm_fast_path, context_pruner]` (works today with Cloudflare).
3. Unblock a decider for `jev_router` (Jev with a card, or build the swappable decider), then
   bench `[no_llm_fast_path, context_pruner, jev_router]`.
4. Write `docs/bench-results-001.md` from `python bench/report.py ...`.
