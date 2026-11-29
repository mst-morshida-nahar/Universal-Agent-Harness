"""Provider-neutral asynchronous agent execution runtime.

Provider adapters own their transport and credentials. The core runtime never
reads, stores, or logs API keys.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Mapping, Protocol, Sequence


class RuntimeErrorBase(Exception):
    """Base exception for runtime failures."""


class ProviderNotFound(RuntimeErrorBase):
    """Raised when a request selects an unregistered model provider."""


class ToolNotFound(RuntimeErrorBase):
    """Raised when the model requests a tool that is not registered."""


class MaxStepsExceeded(RuntimeErrorBase):
    """Raised when the model keeps requesting tools beyond the step limit."""


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_value(cls, value: ToolCall | Mapping[str, Any]) -> ToolCall:
        if isinstance(value, cls):
            return value
        return cls(
            id=str(value["id"]),
            name=str(value["name"]),
            arguments=dict(value.get("arguments") or {}),
        )


@dataclass(frozen=True, slots=True)
class Message:
    role: str
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True, slots=True)
class ModelResponse:
    content: str | None = None
    tool_calls: tuple[ToolCall | Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        normalized = tuple(ToolCall.from_value(call) for call in self.tool_calls)
        object.__setattr__(self, "tool_calls", normalized)


@dataclass(frozen=True, slots=True)
class AgentRequest:
    provider: str
    model: str
    messages: tuple[Message, ...]
    max_steps: int = 8

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be at least 1")


@dataclass(frozen=True, slots=True)
class AgentResult:
    content: str
    messages: tuple[Message, ...]
    steps: int


class ModelProvider(Protocol):
    """Transport-specific adapter contract used by the runtime."""

    async def complete(
        self, messages: Sequence[Message], *, model: str
    ) -> ModelResponse:
        """Return one model response for the supplied conversation."""


ToolHandler = Callable[..., Any | Awaitable[Any]]


class ProviderRegistry:
    """Maps stable provider identifiers to provider adapter instances."""

    def __init__(self) -> None:
        self._providers: dict[str, ModelProvider] = {}

    def register(self, name: str, provider: ModelProvider) -> None:
        if not name.strip():
            raise ValueError("provider name cannot be empty")
        self._providers[name] = provider

    def get(self, name: str) -> ModelProvider:
        try:
            return self._providers[name]
        except KeyError as exc:
            raise ProviderNotFound(f"Provider is not registered: {name}") from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._providers))


class ToolRegistry:
    """Explicit allow-list of tools callable by the model."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolHandler] = {}

    def register(self, name: str, handler: ToolHandler) -> None:
        if not name.strip():
            raise ValueError("tool name cannot be empty")
        self._tools[name] = handler

    async def execute(self, call: ToolCall) -> Any:
        try:
            handler = self._tools[call.name]
        except KeyError as exc:
            raise ToolNotFound(f"Tool is not registered: {call.name}") from exc

        result = handler(**dict(call.arguments))
        if inspect.isawaitable(result):
            return await result
        return result

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))


def _tool_result_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


class AgentRuntime:
    """Runs bounded model/tool cycles with injected provider and tool registries."""

    def __init__(self, *, providers: ProviderRegistry, tools: ToolRegistry) -> None:
        self.providers = providers
        self.tools = tools

    async def run(self, request: AgentRequest) -> AgentResult:
        provider = self.providers.get(request.provider)
        conversation = list(request.messages)

        for step in range(1, request.max_steps + 1):
            response = await provider.complete(tuple(conversation), model=request.model)
            calls = tuple(ToolCall.from_value(call) for call in response.tool_calls)
            conversation.append(
                Message(role="assistant", content=response.content or "", tool_calls=calls)
            )

            if not calls:
                return AgentResult(
                    content=response.content or "",
                    messages=tuple(conversation),
                    steps=step,
                )

            if step == request.max_steps:
                raise MaxStepsExceeded(
                    f"Agent requested additional tools after {request.max_steps} model steps"
                )

            for call in calls:
                result = await self.tools.execute(call)
                conversation.append(
                    Message(
                        role="tool",
                        name=call.name,
                        tool_call_id=call.id,
                        content=_tool_result_content(result),
                    )
                )

        raise MaxStepsExceeded(
            f"Agent did not finish within {request.max_steps} model steps"
        )
