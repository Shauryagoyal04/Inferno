"""bench/run.py: task copies must never write into the original repo."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import run  # noqa: E402


def test_prepare_copy_isolates_node_modules(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "node_modules" / ".vite").mkdir(parents=True)
    (repo / "node_modules" / ".vite" / "results.json").write_text("original")
    (repo / "src.ts").write_text("export const x = 1;\n")
    dest = tmp_path / "copy"

    run.prepare_copy(repo, dest)

    nm = dest / "node_modules"
    assert nm.is_dir() and not nm.is_symlink()
    (nm / ".vite" / "results.json").write_text("written by the copy")  # e.g. vitest's cache
    (nm / "new-pkg").mkdir()                                          # e.g. npm install
    assert (repo / "node_modules" / ".vite" / "results.json").read_text() == "original"
    assert not (repo / "node_modules" / "new-pkg").exists()
    # node_modules stays out of the copy's git baseline
    tracked = subprocess.run(["git", "ls-files"], cwd=dest, capture_output=True, text=True).stdout
    assert "src.ts" in tracked


def test_opencode_cmd_runs_in_the_task_copy(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(run, "opencode_bin", lambda: "opencode")

    class P:
        stdout, stderr = "  --dir  directory to run in\n  --auto   auto-approve permissions", ""

    monkeypatch.setattr(run.subprocess, "run", lambda *a, **k: P())
    assert run.opencode_cmd("inferno/auto", "hi", tmp_path) == [
        "opencode", "run", "-m", "inferno/auto", "--auto", "--dir", str(tmp_path), "hi"]
    # OpenCode reads $PWD, so it must name the copy too; the provider points at --inferno
    env = run.opencode_env("http://127.0.0.1:8788", tmp_path)
    assert env["PWD"] == str(tmp_path)
    cfg = json.loads(env["OPENCODE_CONFIG_CONTENT"])
    assert cfg["provider"]["inferno"]["options"]["baseURL"] == "http://127.0.0.1:8788/openai/v1"


def test_records_for_counts_only_this_attempt(monkeypatch) -> None:
    recent = {"data": [  # newest first, like /stats/recent
        {"label": "base/T2", "started_at": 200.0, "status_code": 429, "usage": {}},
        {"label": "base/T2", "started_at": 150.0, "status_code": 200,
         "usage": {"input_tokens": 10, "output_tokens": 2}},
        {"label": "other/T2", "started_at": 160.0, "status_code": 200, "usage": {}},
        {"label": "base/T2", "started_at": 90.0, "status_code": 200,   # earlier attempt
         "usage": {"input_tokens": 999}},
    ]}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(recent).encode()

    monkeypatch.setattr(run.urllib.request, "urlopen", lambda *a, **k: Resp())
    s = run.summarize(run.records_for("http://x", "base/T2", since=100.0))
    assert (s["calls"], s["input_tokens"], s["errors"], s["rate_limited"]) == (2, 10, 1, 1)
