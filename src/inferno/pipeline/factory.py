"""Build the pipeline from config. No stages configured = pass-through baseline.

Stages run in the order listed in `pipeline.stages`. Recommended order:
  [no_llm_fast_path, context_pruner, jev_router]
(answer what needs no model first, then shrink the request, then pick the model for what is left).
"""

from __future__ import annotations

import httpx

from inferno.config import Settings
from inferno.pipeline.base import Pipeline, Stage
from inferno.registry import ModelRegistry


def build_pipeline(settings: Settings, registry: ModelRegistry,
                   client: httpx.AsyncClient | None = None) -> Pipeline:
    # Local imports avoid an import cycle via forwarder.
    from inferno.pipeline.fast_path import NoLLMFastPath
    from inferno.pipeline.jev_router import JevRouter
    from inferno.pipeline.pruner import ContextPruner
    from inferno.pipeline.side_calls import SideCallRouter
    from inferno.services.cloudflare import CloudflareReranker
    from inferno.services.jev import JevClient

    p, s = settings.pipeline, settings.services
    jev = JevClient(s.jev, client) if client is not None else None
    reranker = CloudflareReranker(s.cloudflare_reranker, client) if client is not None else None
    builders = {
        SideCallRouter.name: lambda: SideCallRouter(p.side_call, registry),
        NoLLMFastPath.name: lambda: NoLLMFastPath(p.fast_path),
        ContextPruner.name: lambda: ContextPruner(p.pruner, reranker, jev),
        JevRouter.name: lambda: JevRouter(p.jev_router, registry, jev),
    }
    stages: list[Stage] = []
    for name in p.stages:
        if name not in builders:
            raise ValueError(f"unknown pipeline stage {name!r}; known: {sorted(builders)}")
        stages.append(builders[name]())
    return Pipeline(stages)
