"""Baseline: an empty pipeline. Every request is forwarded unchanged."""

from inferno.pipeline.base import Pipeline


def passthrough_pipeline() -> Pipeline:
    return Pipeline(stages=[])
