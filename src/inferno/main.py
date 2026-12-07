"""Command-line entry point: `inferno serve [--config PATH] [--host H] [--port N]`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn

from inferno.app import create_app
from inferno.config import Settings, load_settings

LOCAL_CONFIG = Path("config/inferno.yaml")


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader: KEY=VALUE lines, `#` comments; never overrides existing env."""
    if not path.is_file():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif value.startswith("#"):
            value = ""  # empty value followed by a comment: KEY=   # note
        else:
            value = value.split(" #", 1)[0].rstrip()
        if key and value:
            os.environ.setdefault(key, value)


def resolve_config_path(arg: str | None) -> Path | None:
    """--config, else $INFERNO_CONFIG, else ./config/inferno.yaml, else built-in default."""
    if arg:
        return Path(arg)
    if env := os.environ.get("INFERNO_CONFIG"):
        return Path(env)
    return LOCAL_CONFIG if LOCAL_CONFIG.is_file() else None


def banner(settings: Settings, host: str, port: int, config_path: Path | None) -> str:
    """Startup summary. Shows whether key env vars are set, never their values."""
    base = f"http://{host}:{port}"
    lines = [f"Inferno listening on {base}", f"  config: {config_path or '(built-in default)'}"]
    lines.append("  providers:")
    for p in settings.providers:
        if p.auth == "passthrough":
            auth = "passthrough (client credentials)"
        else:
            state = "set" if p.api_key() else "MISSING"
            auth = f"inject ${p.api_key_env or '(no api_key_env)'} [{state}]"
        lines.append(f"    - {p.name:<12} {p.protocol:<9} {p.base_url}  auth: {auth}")
    if settings.virtual_models:
        lines.append("  virtual models: " + ", ".join(settings.virtual_models))
    stages = settings.pipeline.stages
    lines.append("  pipeline: " + (" → ".join(stages) if stages else "(empty: pass-through)"))
    if stages:
        for name, svc in (("jev", settings.services.jev),
                          ("cloudflare_reranker", settings.services.cloudflare_reranker)):
            state = "ready" if svc.available() else f"off (set ${svc.api_key_env})"
            lines.append(f"    - {name:<20} {svc.model}  {state}")
    lines.append("  agents:")
    lines.append(f"    Claude Code:  ANTHROPIC_BASE_URL={base}")
    lines.append(f"    OpenAI-compatible (OpenCode): baseURL={base}/openai/v1")
    return "\n".join(lines)


def _serve(args: argparse.Namespace) -> None:
    load_dotenv()
    config_path = resolve_config_path(args.config)
    settings = load_settings(config_path)
    host = args.host or settings.server.host
    port = args.port or settings.server.port
    print(banner(settings, host, port, config_path), file=sys.stderr, flush=True)
    uvicorn.run(create_app(settings), host=host, port=port, log_config=None, access_log=False)


def cli(argv: list[str] | None = None) -> None:
    """Parse arguments and run the chosen subcommand."""
    parser = argparse.ArgumentParser(
        prog="inferno", description="Local LLM proxy for coding agents"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the proxy server")
    serve.add_argument("--config", help="YAML config path")
    serve.add_argument("--host", help="bind host (default: server.host from config)")
    serve.add_argument("--port", type=int, help="bind port (default: server.port from config)")
    serve.set_defaults(func=_serve)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    cli()
