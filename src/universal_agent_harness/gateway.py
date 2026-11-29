"""Model routing layer above the provider-neutral agent runtime."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .runtime import AgentRequest, AgentResult, AgentRuntime, Message, RuntimeErrorBase


class ModelRouteNotFound(RuntimeErrorBase):
    """Raised when a caller requests an unknown model route."""


@dataclass(frozen=True, slots=True)
class ModelRoute:
    name: str
    provider: str
    model: str


class ModelGateway:
    """Resolves logical route names to provider/model pairs."""

    def __init__(self, *, runtime: AgentRuntime) -> None:
        self.runtime = runtime
        self._routes: dict[str, ModelRoute] = {}

    def register_route(self, name: str, *, provider: str, model: str) -> None:
        if not name.strip() or not provider.strip() or not model.strip():
            raise ValueError("route name, provider, and model must be non-empty")
        self._routes[name] = ModelRoute(name=name, provider=provider, model=model)

    def route(self, name: str) -> ModelRoute:
        try:
            return self._routes[name]
        except KeyError as exc:
            raise ModelRouteNotFound(f"Model route is not configured: {name}") from exc

    def routes(self) -> tuple[ModelRoute, ...]:
        return tuple(self._routes[name] for name in sorted(self._routes))

    async def run(
        self, route: str, messages: Sequence[Message], *, max_steps: int = 8
    ) -> AgentResult:
        selected = self.route(route)
        return await self.runtime.run(
            AgentRequest(
                provider=selected.provider,
                model=selected.model,
                messages=tuple(messages),
                max_steps=max_steps,
            )
        )
