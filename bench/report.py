"""Compare benchmark runs side by side.

    python bench/report.py                      # list runs
    python bench/report.py baseline sidecall    # compare; first run is the reference

If a run has several attempts at the same task, the latest attempt is used.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RESULTS = Path.home() / ".inferno" / "bench" / "results.jsonl"
METRICS = [("calls", "calls"), ("input_tokens", "input"), ("cached_tokens", "cached input"),
           ("output_tokens", "output"), ("thinking_tokens", "thinking"),
           ("wall_s", "wall s"), ("routed", "routed calls"),
           ("errors", "errors"), ("rate_limited", "429s")]


def load() -> dict[str, dict[str, dict]]:
    runs: dict[str, dict[str, dict]] = {}
    if RESULTS.exists():
        for line in RESULTS.open():
            r = json.loads(line)
            runs.setdefault(r["run"], {})[r["task"]] = r  # latest attempt wins
    return runs


def pct(new: float, old: float) -> str:
    if not old:
        return ""
    return f"{(new - old) / old * 100:+.0f}%"


def main() -> None:
    runs = load()
    names = sys.argv[1:]
    if not names:
        for name, tasks in runs.items():
            passed = sum(t["passed"] for t in tasks.values())
            print(f"{name:<20} {passed}/{len(tasks)} passed")
        return
    missing = [n for n in names if n not in runs]
    if missing:
        sys.exit(f"unknown run(s): {missing}. Known: {list(runs)}")
    ref = runs[names[0]]
    task_ids = sorted({t for n in names for t in runs[n]})

    header = f'{"task":<6}' + "".join(f"{n[:14]:>16}" for n in names)
    for key, title in [("passed", "result")] + METRICS:
        print(f"\n== {title} ==\n{header}")
        totals = {n: 0.0 for n in names}
        for tid in task_ids:
            cells = []
            for n in names:
                r = runs[n].get(tid)
                if r is None:
                    cells.append(f'{"-":>16}')
                    continue
                v = r.get(key, 0)
                if key == "passed":
                    cells.append(f'{"PASS" if v else "FAIL":>16}')
                    totals[n] += v
                    continue
                totals[n] += v
                base = ref.get(tid, {}).get(key)
                delta = pct(v, base) if n != names[0] and base is not None else ""
                cells.append(f"{v:>10,.0f}{delta:>6}")
            print(f"{tid:<6}" + "".join(cells))
        total_cells = []
        for n in names:
            d = pct(totals[n], totals[names[0]]) if n != names[0] and key != "passed" else ""
            total_cells.append(f"{totals[n]:>10,.0f}{d:>6}")
        print(f'{"total":<6}' + "".join(total_cells))


if __name__ == "__main__":
    main()
