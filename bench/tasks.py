"""Benchmark tasks for the hava_badlo repo. Each task: prompt, optional setup, automatic check.

Checks run inside the task's private copy of the repo, after the agent finishes.
A check returns (passed, detail). Keep prompts fixed: changing one invalidates comparisons.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

Check = Callable[[Path, str, dict], tuple[bool, str]]


@dataclass
class Task:
    id: str
    kind: str
    prompt: str
    check: Check
    setup: Callable[[Path], None] | None = None
    needs_truth: bool = False  # check needs facts measured on the pristine repo
    tags: list[str] = field(default_factory=list)


def sh(cmd: str, cwd: Path, timeout: int = 300) -> tuple[int, str]:
    p = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr)[-4000:]


def tail(text: str, n: int = 3000) -> str:
    return text[-n:]


# -- T0 chat -----------------------------------------------------------------------------------

def check_t0(_: Path, out: str, __: dict) -> tuple[bool, str]:
    ok = "commit" in out.lower()
    return ok, "mentions commits" if ok else "answer does not mention commits"


# -- T1 explain --------------------------------------------------------------------------------

def check_t1(_: Path, out: str, __: dict) -> tuple[bool, str]:
    text = tail(out, 6000)
    found = [n for n in ("concToAqi", "exposureAqi") if n in text]
    return len(found) == 2, f"named: {found or 'none'}"


# -- T2 run tests and report -------------------------------------------------------------------

def check_t2(_: Path, out: str, truth: dict) -> tuple[bool, str]:
    text = tail(out)
    passed, files = str(truth["tests_passed"]), str(truth["test_files"])
    has_p = re.search(rf"\b{passed}\b", text) is not None
    has_f = re.search(rf"\b{files}\b", text) is not None
    return has_p and has_f, f"expects {passed} tests / {files} files; found tests={has_p} files={has_f}"


# -- T3 feature with hidden test ---------------------------------------------------------------

HIDDEN_T3 = """import { describe, expect, it } from 'vitest';
import { aqiCategory } from '../src/engine/air';

describe('bench: aqiCategory', () => {
  it('uses Indian AQI bands with inclusive upper bounds', () => {
    const cases: [number, string][] = [
      [0, 'Good'], [50, 'Good'], [51, 'Satisfactory'], [100, 'Satisfactory'],
      [101, 'Moderate'], [200, 'Moderate'], [201, 'Poor'], [300, 'Poor'],
      [301, 'Very Poor'], [400, 'Very Poor'], [401, 'Severe'], [500, 'Severe'],
    ];
    for (const [aqi, label] of cases) expect(aqiCategory(aqi)).toBe(label);
  });
});
"""


def check_t3(repo: Path, _: str, __: dict) -> tuple[bool, str]:
    hidden = repo / "tests" / "bench_hidden_aqi_category.test.ts"
    hidden.write_text(HIDDEN_T3)
    code, log = sh("npx vitest run tests/bench_hidden_aqi_category.test.ts", repo)
    hidden.unlink()
    return code == 0, "hidden test passed" if code == 0 else "hidden test failed: " + log[-600:]


# -- T4 write tests ----------------------------------------------------------------------------

def check_t4(repo: Path, _: str, __: dict) -> tuple[bool, str]:
    f = repo / "tests" / "rng.test.ts"
    if not f.exists():
        return False, "tests/rng.test.ts not created"
    n = len(re.findall(r"\b(?:it|test)\s*\(", f.read_text()))
    code, log = sh("npx vitest run tests/rng.test.ts", repo)
    ok = code == 0 and n >= 3
    return ok, f"{n} test cases, vitest exit {code}" + ("" if ok else ": " + log[-400:])


# -- T5 bug fix --------------------------------------------------------------------------------

BUG_FILE = "src/engine/core.ts"
BUG_GOOD = "((c - cl) * (ih - il))"
BUG_BAD = "((c - il) * (ih - il))"


def setup_t5(repo: Path) -> None:
    f = repo / BUG_FILE
    src = f.read_text()
    if BUG_GOOD not in src:
        raise RuntimeError("T5 setup: concToAqi no longer has the expected line; update bench/tasks.py")
    f.write_text(src.replace(BUG_GOOD, BUG_BAD, 1))
    code, _ = sh("npx vitest run tests/engine.test.ts", repo)
    if code == 0:
        raise RuntimeError("T5 setup: injected bug did not make the tests fail")


def check_t5(repo: Path, _: str, truth: dict) -> tuple[bool, str]:
    if _hash_tree(repo / "tests") != truth["tests_hash"]:
        return False, "test files were modified (not allowed)"
    code, log = sh("npx vitest run", repo, timeout=600)
    return code == 0, "full suite passes" if code == 0 else "suite still failing: " + log[-400:]


# -- T6 multi-file rename ----------------------------------------------------------------------

def check_t6(repo: Path, _: str, __: dict) -> tuple[bool, str]:
    left = subprocess.run("grep -rlw seasonOf src tests", shell=True, cwd=repo,
                          capture_output=True, text=True).stdout.split()
    if left:
        return False, f"seasonOf still in: {left[:5]}"
    if "getSeason" not in (repo / "src/engine/core.ts").read_text():
        return False, "getSeason not defined in core.ts"
    tc, tlog = sh("npx tsc --noEmit -p .", repo, timeout=600)
    if tc != 0:
        return False, "typecheck failed: " + tlog[-400:]
    vc, vlog = sh("npx vitest run", repo, timeout=600)
    return vc == 0, "renamed, typecheck + tests pass" if vc == 0 else "tests fail: " + vlog[-400:]


# -- shared ------------------------------------------------------------------------------------

def _hash_tree(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(path)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def measure_truth(repo: Path) -> dict:
    """Facts from the pristine repo that some checks compare against."""
    report = repo / ".bench_vitest.json"
    sh(f"npx vitest run --reporter=json --outputFile={report.name}", repo, timeout=600)
    data = json.loads(report.read_text())
    report.unlink()
    return {
        "tests_passed": data["numPassedTests"],
        "test_files": len(data["testResults"]),
        "tests_hash": _hash_tree(repo / "tests"),
    }


TASKS: list[Task] = [
    Task("T0", "chat", "In one sentence: what does `git rebase` do?", check_t0),
    Task("T1", "explain",
         "In this project, how is the AQI shown to the player computed from pollutant "
         "concentration? Name the exact functions and files involved. Do not change any files.",
         check_t1),
    Task("T2", "run-command",
         "Run this project's test suite and tell me exactly how many tests passed and how many "
         "test files ran. Do not change any files.",
         check_t2, needs_truth=True),
    Task("T3", "feature",
         "Add an exported function `aqiCategory(aqi: number): string` to src/engine/air.ts that "
         "returns the Indian AQI category: 0-50 'Good', 51-100 'Satisfactory', 101-200 "
         "'Moderate', 201-300 'Poor', 301-400 'Very Poor', above 400 'Severe'. Make sure the "
         "project still typechecks.",
         check_t3),
    Task("T4", "write-tests",
         "Write unit tests for src/engine/rng.ts in a new file tests/rng.test.ts (vitest). Cover "
         "determinism for the same seed, the output range of nextRandom, and pick(). Run them "
         "and make sure they pass.",
         check_t4),
    Task("T5", "bug-fix",
         "The test suite is failing. Find and fix the bug in the source code. Do not modify any "
         "test files. Run the tests to confirm they pass.",
         check_t5, setup=setup_t5, needs_truth=True),
    Task("T6", "refactor",
         "Rename the function `seasonOf` to `getSeason` everywhere in the project (definition, "
         "all call sites and imports, including tests). Then run the typecheck and tests to "
         "confirm nothing broke.",
         check_t6),
]
