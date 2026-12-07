"""Model registry: resolves the model name an agent sent into a concrete upstream Target.

Resolution order (see docs/SPEC.md, "Model resolution"):
  1. virtual model (`auto`, `fast`, ... also accepted as `inferno/<name>`)
  2. `<provider>/<rest>` alias for a configured provider
  3. the ingress protocol's default provider, model unchanged
"""

from __future__ import annotations

from inferno.config import Protocol, Settings
from inferno.models import Target

VIRTUAL_PREFIX = "inferno/"


class ResolutionError(Exception):
    """The request cannot be routed (no provider, or a cross-protocol target)."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ModelRegistry:
    """Maps (ingress protocol, requested model) to a Target using the loaded Settings."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def resolve(self, ingress: Protocol, model: str | None) -> Target:
        """Resolve a requested model. Raises ResolutionError if it cannot be served."""
        target = self._match_virtual(model) or self._match_alias(model)
        if target is None:
            target = self._default_target(ingress, model)
        if target.protocol != ingress:
            raise ResolutionError(
                f"model {model!r} resolves to provider {target.provider!r} "
                f"({target.protocol} protocol) but the request arrived on the {ingress} "
                "endpoint: cross-protocol translation not implemented yet"
            )
        return target

    def list_models(self, ingress: Protocol) -> list[str]:
        """Configured virtual model names, in config order.

        `ingress` is accepted for future per-protocol filtering; all names are returned today.
        """
        _ = ingress
        return list(self.settings.virtual_models)

    def _match_virtual(self, model: str | None) -> Target | None:
        if not model:
            return None
        name = model
        if name not in self.settings.virtual_models and name.startswith(VIRTUAL_PREFIX):
            name = name[len(VIRTUAL_PREFIX) :]
        vm = self.settings.virtual_models.get(name)
        if vm is None:
            return None
        return self._target(vm.provider, vm.model, virtual_model=name)

    def _match_alias(self, model: str | None) -> Target | None:
        if not model or "/" not in model:
            return None
        provider_name, rest = model.split("/", 1)
        if not rest or self.settings.provider(provider_name) is None:
            return None
        return self._target(provider_name, rest)

    def _default_target(self, ingress: Protocol, model: str | None) -> Target:
        provider_name = getattr(self.settings.defaults, ingress)
        if provider_name is None:
            raise ResolutionError(
                f"no default provider configured for the {ingress} endpoint "
                f"(set defaults.{ingress} in the config, or use a virtual model / "
                "<provider>/<model> alias)"
            )
        return self._target(provider_name, model or "")

    def _target(self, provider_name: str, model: str, virtual_model: str | None = None) -> Target:
        provider = self.settings.provider(provider_name)
        if provider is None:  # guarded by Settings validation; kept for safety
            raise ResolutionError(f"unknown provider {provider_name!r}")
        return Target(
            provider=provider.name,
            model=model,
            protocol=provider.protocol,
            virtual_model=virtual_model,
        )
