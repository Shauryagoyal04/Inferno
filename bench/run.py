"""Run the benchmark suite through Inferno and record results.

Usage (Inferno must be running in another terminal):
    python bench/run.py --run baseline --repo ~/Developer/Practice/game/hava_badlo
    python bench/run.py --run baseline --tasks T1,T3        # subset
    python bench/report.py baseline sidecall                 # compare runs

Each task runs in a fresh copy of the repo under ~/.inferno/bench/<run>/<task>/ (your repo is
never modified). Inferno stamps every model call with the label "<run>/<task>", so tokens,
calls and latency per task come from Inferno itself (and are also in ~/.inferno/requests.jsonl).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from tasks import TASKS, Task, measure_truth  # noqa: E402

HOME = Path.home() / ".inferno"
BENCH = HOME / "bench"
RESULTS = BENCH / "results.jsonl"
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
IGNORE = shutil.ignore_patterns("node_modules", "dist", ".git", ".claude", ".DS_Store")


def post_label(base: str, label: str | None) -> None:
    req = urllib.request.Request(
        f"{base}/bench/label", data=json.dumps({"label": label}).encode(),
        headers={"content-type": "application/json"}, method="POST")
    urllib.request.urlopen(req, timeout=5).read()


def check_inferno(base: str) -> None:
    try:
        urllib.request.urlopen(f"{base}/healthz", timeout=3).read()
        urllib.request.urlopen(f"{base}/bench/label", timeout=3).read()
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Inferno is not reachable at {base} (start it with `inferno serve`): {exc}")


def prepare_copy(repo: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(repo, dest, ignore=IGNORE)
    if (repo / "node_modules").exists():
        clone_node_modules(repo / "node_modules", dest / "node_modules")
    git = "git -c user.name=bench -c user.email=bench@local"
    subprocess.run(f"git init -q && git add -A && {git} commit -qm pristine", shell=True,
                   cwd=dest, check=True)


def clone_node_modules(src: Path, dest: Path) -> None:
    """Give the copy its own node_modules. A symlink is not enough: vitest writes its cache
    (node_modules/.vite/vitest/results.json) and an agent may `npm install`, both of which would
    modify the original repo. A copy-on-write clone is near-instant and uses no extra disk."""
    for cmd in (["cp", "-cRp", str(src), str(dest)],                # macOS APFS clonefile
                ["cp", "-a", "--reflink=auto", str(src), str(dest)]):  # Linux (GNU cp)
        if subprocess.run(cmd, capture_output=True).returncode == 0:
            return
        shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(src, dest, symlinks=True)


def opencode_bin() -> str | None:
    """opencode's installer puts it in ~/.opencode/bin, which only interactive shells add to PATH."""
    found = shutil.which("opencode")
    fallback = Path.home() / ".opencode" / "bin" / "opencode"
    return found or (str(fallback) if fallback.exists() else None)


def opencode_cmd(model: str, prompt: str, workdir: Path | None = None) -> list[str]:
    exe = opencode_bin() or "opencode"
    help_text = subprocess.run([exe, "run", "--help"], capture_output=True, text=True)
    flags = help_text.stdout + help_text.stderr
    auto = ["--auto"] if "--auto" in flags else []
    # OpenCode takes its project dir from $PWD, not the process cwd, so subprocess(cwd=...) alone
    # runs the agent in whatever directory bench/run.py was started from. Name it explicitly.
    where = ["--dir", str(workdir)] if workdir and "--dir" in flags else []
    return [exe, "run", "-m", model, *auto, *where, prompt]


def opencode_env(inferno: str, workdir: Path) -> dict[str, str]:
    """Point OpenCode's `inferno` provider at the Inferno this run measures (--inferno), whatever
    port ~/.config/opencode/opencode.json names. OPENCODE_CONFIG_CONTENT is merged over it."""
    provider = {"inferno": {
        "npm": "@ai-sdk/openai-compatible", "name": "Inferno",
        "options": {"baseURL": f"{inferno.rstrip('/')}/openai/v1", "apiKey": "local"},
        "models": {m: {"name": f"Inferno {m}"} for m in ("auto", "fast", "smart")}}}
    return {**os.environ, "NO_COLOR": "1", "PWD": str(workdir),
            "OPENCODE_CONFIG_CONTENT": json.dumps({"provider": provider})}


def records_for(base: str, label: str, since: float = 0.0) -> list[dict]:
    """This attempt's model calls, from Inferno's in-memory recent buffer (newest first).
    `since` drops earlier attempts of the same task in the same run (re-runs after a 429)."""
    with urllib.request.urlopen(f"{base}/stats/recent?limit=500", timeout=5) as resp:
        data = json.loads(resp.read())["data"]
    return [r for r in reversed(data)
            if r.get("label") == label and (r.get("started_at") or 0) >= since]


def summarize(recs: list[dict]) -> dict:
    def total(key: str) -> int:
        return sum((r.get("usage") or {}).get(key) or 0 for r in recs)

    return {
        "calls": len(recs),
        "input_tokens": total("input_tokens"),
        "cached_tokens": total("cache_read_input_tokens"),
        "output_tokens": total("output_tokens"),
        "thinking_tokens": total("thinking_tokens"),
        "model_time_s": round(sum(r.get("latency_ms") or 0 for r in recs) / 1000, 1),
        "errors": sum(1 for r in recs if (r.get("status_code") or 0) >= 400 or r.get("error_type")),
        "rate_limited": sum(1 for r in recs if r.get("status_code") == 429),
        "routed": sum(1 for r in recs if r.get("routed_by")),
        "models": sorted({f'{r.get("provider")}/{r.get("upstream_model")}' for r in recs}),
    }


def run_task(task: Task, args: argparse.Namespace, truth: dict) -> dict:
    label = f"{args.run}/{task.id}"
    work = BENCH / args.run / task.id
    prepare_copy(args.repo, work)
    if task.setup:
        task.setup(work)
        subprocess.run("git -c user.name=bench -c user.email=bench@local commit -qam setup",
                       shell=True, cwd=work)

    started = time.time()
    post_label(args.inferno, label)
    timed_out = False
    try:
        proc = subprocess.run(opencode_cmd(args.model, task.prompt, work), cwd=work,
                              capture_output=True, text=True, timeout=args.timeout,
                              env=opencode_env(args.inferno, work))
        output = ANSI.sub("", proc.stdout + "\n" + proc.stderr)
        exit_code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out, exit_code = True, -1
        output = ANSI.sub("", (exc.stdout or b"").decode(errors="replace")
                          if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
    finally:
        post_label(args.inferno, None)
    wall = round(time.time() - started, 1)
    (work.parent / f"{task.id}.output.txt").write_text(output)

    time.sleep(0.5)  # let the last record land
    try:
        passed, detail = task.check(work, output, truth)
    except Exception as exc:  # noqa: BLE001
        passed, detail = False, f"check crashed: {exc}"
    if timed_out:
        passed, detail = False, f"timed out after {args.timeout}s; " + detail
    changed = subprocess.run("git status --porcelain | wc -l", shell=True, cwd=work,
                             capture_output=True, text=True).stdout.strip()
    return {
        "run": args.run, "task": task.id, "kind": task.kind, "passed": passed, "detail": detail,
        "wall_s": wall, "agent_exit": exit_code, "files_changed": int(changed or 0),
        "model": args.model, "ts": started, **summarize(records_for(args.inferno, label, since=started)),
    }


def print_row(r: dict) -> None:
    mark = "PASS" if r["passed"] else "FAIL"
    print(f'{r["task"]:<4}{r["kind"]:<13}{mark:<6}{r["calls"]:>5}{r["input_tokens"]:>10}'
          f'{r["cached_tokens"]:>9}{r["output_tokens"]:>8}{r["wall_s"]:>8}s  {r["detail"][:70]}',
          flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", required=True, help="name for this run, e.g. baseline, sidecall")
    ap.add_argument("--repo", type=Path,
                    default=Path.home() / "Developer/Practice/game/hava_badlo")
    ap.add_argument("--tasks", default="all", help="comma list, e.g. T1,T3 (default all)")
    ap.add_argument("--model", default="inferno/auto")
    ap.add_argument("--inferno", default="http://127.0.0.1:8787")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per task")
    args = ap.parse_args()
    args.repo = args.repo.expanduser().resolve()

    check_inferno(args.inferno)
    if opencode_bin() is None:
        sys.exit("opencode not found on PATH or in ~/.opencode/bin")
    wanted = None if args.tasks == "all" else set(args.tasks.split(","))
    tasks = [t for t in TASKS if wanted is None or t.id in wanted]

    truth: dict = {}
    if any(t.needs_truth for t in tasks):
        print("measuring the pristine repo (runs its test suite once)...", flush=True)
        pristine = BENCH / args.run / "_pristine"
        prepare_copy(args.repo, pristine)
        truth = measure_truth(pristine)

    print(f'\nrun "{args.run}"  model {args.model}\n')
    print(f'{"id":<4}{"kind":<13}{"res":<6}{"calls":>5}{"input":>10}{"cached":>9}{"output":>8}'
          f'{"wall":>9}  detail')
    BENCH.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in tasks:
        row = run_task(task, args, truth)
        rows.append(row)
        with RESULTS.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print_row(row)

    n_pass = sum(r["passed"] for r in rows)
    print(f'\n{n_pass}/{len(rows)} passed · {sum(r["calls"] for r in rows)} calls · '
          f'{sum(r["input_tokens"] for r in rows):,} input tokens · '
          f'{sum(r["output_tokens"] for r in rows):,} output · '
          f'{sum(r["wall_s"] for r in rows):.0f}s')
    print(f"results: {RESULTS}   agent outputs: {BENCH / args.run}")


if __name__ == "__main__":
    main()
