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


class ToolArgumentError(RuntimeErrorBase):
    """Raised when model-supplied arguments do not match a tool contract."""


class ToolApprovalRequired(RuntimeErrorBase):
    """Raised when a tool requires approval that was not granted."""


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
    agent_id: str | None = None
    correlation_id: str | None = None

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
        self, messages: Sequence[Message], *, model: str,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> ModelResponse:
        """Return one model response for the supplied conversation."""


ToolHandler = Callable[..., Any | Awaitable[Any]]
ApprovalHandler = Callable[["ToolCall", "ToolDefinition"], bool | Awaitable[bool]]


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    parameters: Mapping[str, Any]
    requires_approval: bool = False

    def provider_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.parameters),
            },
        }


def _validate_schema_definition(schema: Mapping[str, Any]) -> None:
    if schema.get("type") != "object":
        raise ValueError("tool parameters must be a JSON Schema object")
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    if not isinstance(properties, Mapping) or not isinstance(required, list):
        raise ValueError("tool parameters contain an invalid JSON Schema object")
    if any(not isinstance(key, str) or not isinstance(value, Mapping)
           for key, value in properties.items()):
        raise ValueError("tool properties must map names to JSON Schema objects")
    if any(key not in properties for key in required):
        raise ValueError("tool required fields must exist in properties")
    allowed_types = {"object", "array", "string", "integer", "number", "boolean", "null"}
    for definition in properties.values():
        field_type = definition.get("type")
        if field_type is not None and field_type not in allowed_types:
            raise ValueError("tool parameters use an unsupported JSON Schema type")


def _validate_tool_arguments(
    name: str, arguments: Mapping[str, Any], schema: Mapping[str, Any]
) -> None:
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    missing = [key for key in required if key not in arguments]
    if missing:
        raise ToolArgumentError(
            f"tool {name!r} is missing required arguments: {', '.join(missing)}"
        )
    if schema.get("additionalProperties", True) is False:
        extra = sorted(set(arguments) - set(properties))
        if extra:
            raise ToolArgumentError(
                f"tool {name!r} received unknown arguments: {', '.join(extra)}"
            )
    for key, value in arguments.items():
        definition = properties.get(key)
        if definition is None:
            continue
        expected = definition.get("type")
        valid = {
            "string": lambda item: isinstance(item, str),
            "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
            "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
            "boolean": lambda item: isinstance(item, bool),
            "object": lambda item: isinstance(item, Mapping),
            "array": lambda item: isinstance(item, list),
            "null": lambda item: item is None,
        }
        if expected in valid and not valid[expected](value):
            raise ToolArgumentError(
                f"tool {name!r} argument {key!r} must be {expected}"
            )
        if "enum" in definition and value not in definition["enum"]:
            raise ToolArgumentError(
                f"tool {name!r} argument {key!r} is not an allowed value"
            )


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
    """Explicit allow-list with JSON-schema contracts and optional approval gates."""

    def __init__(self, *, approval_handler: ApprovalHandler | None = None) -> None:
        self._tools: dict[str, tuple[ToolHandler, ToolDefinition]] = {}
        self._approval_handler = approval_handler

    def register(
        self, name: str, handler: ToolHandler, *, description: str = "",
        parameters: Mapping[str, Any] | None = None, requires_approval: bool = False,
    ) -> None:
        if not name.strip():
            raise ValueError("tool name cannot be empty")
        if parameters is None:
            signature = inspect.signature(handler)
            properties = {key: {} for key in signature.parameters}
            required = [
                key for key, parameter in signature.parameters.items()
                if parameter.default is inspect.Parameter.empty
                and parameter.kind in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
            ]
            parameters = {
                "type": "object", "properties": properties,
                "required": required, "additionalProperties": False,
            }
        _validate_schema_definition(parameters)
        if name in self._tools:
            raise ValueError(f"tool is already registered: {name}")
        definition = ToolDefinition(
            name=name, description=description or name.replace("_", " "),
            parameters=dict(parameters), requires_approval=requires_approval,
        )
        self._tools[name] = (handler, definition)

    def definitions(self) -> tuple[ToolDefinition, ...]:
        return tuple(self._tools[name][1] for name in sorted(self._tools))

    def provider_schemas(self) -> tuple[dict[str, Any], ...]:
        return tuple(definition.provider_schema() for definition in self.definitions())

    async def execute(self, call: ToolCall) -> Any:
        try:
            handler, definition = self._tools[call.name]
        except KeyError as exc:
            raise ToolNotFound(f"Tool is not registered: {call.name}") from exc
        arguments = dict(call.arguments)
        _validate_tool_arguments(call.name, arguments, definition.parameters)
        if definition.requires_approval:
            if self._approval_handler is None:
                raise ToolApprovalRequired(
                    f"Tool {call.name!r} requires explicit approval before execution"
                )
            approved = self._approval_handler(call, definition)
            if inspect.isawaitable(approved):
                approved = await approved
            if approved is not True:
                raise ToolApprovalRequired(
                    f"Approval was not granted for tool {call.name!r}"
                )
        result = handler(**arguments)
        if inspect.isawaitable(result):
            return await result
        return result

    def merge(self, other: "ToolRegistry") -> tuple[str, ...]:
        """Atomically add registrations from another registry without overwrites."""
        duplicates = set(self._tools).intersection(other._tools)
        if duplicates:
            raise ValueError(f"tools already registered: {', '.join(sorted(duplicates))}")
        self._tools.update(other._tools)
        return tuple(sorted(other._tools))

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

    def __init__(
        self, *, providers: ProviderRegistry, tools: ToolRegistry,
        permission_policy: Any | None = None, audit_trail: Any | None = None,
    ) -> None:
        self.providers = providers
        self.tools = tools
        self.permission_policy = permission_policy
        self.audit_trail = audit_trail
        if (permission_policy is None) != (audit_trail is None):
            raise ValueError("permission_policy and audit_trail must be configured together")

    async def run(self, request: AgentRequest) -> AgentResult:
        provider = self.providers.get(request.provider)
        conversation = list(request.messages)
        allowed_tool_names: frozenset[str] | None = None
        if self.permission_policy is not None:
            if not request.agent_id:
                from .governance import PermissionDenied
                raise PermissionDenied("agent_id is required when runtime governance is enabled")
            try:
                profile = self.permission_policy.profile_for(request.agent_id)
            except Exception as exc:
                self.audit_trail.record(
                    actor=request.agent_id, action="runtime:access", decision="denied",
                    correlation_id=request.correlation_id or "unscoped",
                    details={"reason": "unknown_or_unprofiled_agent"},
                )
                raise
            allowed_tool_names = profile.allowed_tools

        for step in range(1, request.max_steps + 1):
            tool_schemas = self.tools.provider_schemas()
            if allowed_tool_names is not None:
                tool_schemas = tuple(
                    schema for schema in tool_schemas
                    if schema["function"]["name"] in allowed_tool_names
                )
            if tool_schemas and "tools" in inspect.signature(provider.complete).parameters:
                response = await provider.complete(
                    tuple(conversation), model=request.model, tools=tool_schemas
                )
            else:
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
                if allowed_tool_names is not None and call.name not in allowed_tool_names:
                    self.audit_trail.record(
                        actor=request.agent_id,
                        action=f"tool:{call.name}",
                        decision="denied",
                        correlation_id=request.correlation_id or "unscoped",
                        details={"reason": "tool_not_allowlisted", "tool_call_id": call.id},
                    )
                    from .governance import PermissionDenied
                    raise PermissionDenied(
                        f"agent {request.agent_id!r} is not allowed to use tool {call.name!r}"
                    )
                try:
                    result = await self.tools.execute(call)
                except Exception as exc:
                    if self.audit_trail is not None:
                        self.audit_trail.record(
                            actor=request.agent_id,
                            action=f"tool:{call.name}",
                            decision="failed",
                            correlation_id=request.correlation_id or "unscoped",
                            details={"error_type": type(exc).__name__, "tool_call_id": call.id},
                        )
                    raise
                if self.audit_trail is not None:
                    self.audit_trail.record(
                        actor=request.agent_id,
                        action=f"tool:{call.name}",
                        decision="allowed",
                        correlation_id=request.correlation_id or "unscoped",
                        details={"tool_call_id": call.id},
                    )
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
