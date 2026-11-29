from __future__ import annotations

import asyncio

import pytest

from universal_agent_harness.runtime import (
    AgentRequest,
    AgentRuntime,
    MaxStepsExceeded,
    Message,
    ModelResponse,
    ProviderNotFound,
    ProviderRegistry,
    ToolNotFound,
    ToolRegistry,
)


class QueueProvider:
    def __init__(self, responses: list[ModelResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[tuple[Message, ...], str]] = []

    async def complete(self, messages: tuple[Message, ...], *, model: str) -> ModelResponse:
        self.calls.append((messages, model))
        return self.responses.pop(0)


def make_runtime(provider: QueueProvider) -> AgentRuntime:
    providers = ProviderRegistry()
    providers.register("test", provider)
    return AgentRuntime(providers=providers, tools=ToolRegistry())


def test_runtime_returns_final_provider_response() -> None:
    provider = QueueProvider([ModelResponse(content="Hello from the agent.")])
    runtime = make_runtime(provider)
    request = AgentRequest(
        provider="test",
        model="test-model",
        messages=(Message(role="user", content="Say hello"),),
    )

    result = asyncio.run(runtime.run(request))

    assert result.content == "Hello from the agent."
    assert result.steps == 1
    assert result.messages[-1] == Message(role="assistant", content="Hello from the agent.")
    assert provider.calls[0][1] == "test-model"


def test_runtime_executes_tool_and_returns_follow_up_response() -> None:
    provider = QueueProvider(
        [
            ModelResponse(
                tool_calls=(
                    {"id": "call-1", "name": "add", "arguments": {"a": 2, "b": 3}},
                )
            ),
            ModelResponse(content="The result is 5."),
        ]
    )
    tools = ToolRegistry()
    tools.register("add", lambda a, b: a + b)
    providers = ProviderRegistry()
    providers.register("test", provider)
    runtime = AgentRuntime(providers=providers, tools=tools)
    request = AgentRequest(
        provider="test",
        model="test-model",
        messages=(Message(role="user", content="Add 2 and 3"),),
    )

    result = asyncio.run(runtime.run(request))

    assert result.content == "The result is 5."
    assert result.steps == 2
    assert any(message.role == "tool" and message.content == "5" for message in result.messages)


def test_runtime_rejects_unknown_provider() -> None:
    runtime = AgentRuntime(providers=ProviderRegistry(), tools=ToolRegistry())
    request = AgentRequest(
        provider="missing",
        model="any",
        messages=(Message(role="user", content="Hello"),),
    )

    with pytest.raises(ProviderNotFound):
        asyncio.run(runtime.run(request))


def test_runtime_stops_at_configured_model_step_limit() -> None:
    provider = QueueProvider(
        [
            ModelResponse(content=None, tool_calls=({"id": "c1", "name": "noop", "arguments": {}},)),
            ModelResponse(content=None, tool_calls=({"id": "c2", "name": "noop", "arguments": {}},)),
        ]
    )
    tools = ToolRegistry()
    tools.register("noop", lambda: "ok")
    providers = ProviderRegistry()
    providers.register("test", provider)
    runtime = AgentRuntime(providers=providers, tools=tools)
    request = AgentRequest(
        provider="test",
        model="test-model",
        messages=(Message(role="user", content="Keep going"),),
        max_steps=1,
    )

    with pytest.raises(MaxStepsExceeded):
        asyncio.run(runtime.run(request))


def test_runtime_rejects_unknown_tool_instead_of_silently_skipping() -> None:
    provider = QueueProvider(
        [ModelResponse(tool_calls=({"id": "c1", "name": "not-registered", "arguments": {}},))]
    )
    runtime = make_runtime(provider)
    request = AgentRequest(
        provider="test",
        model="test-model",
        messages=(Message(role="user", content="Use a tool"),),
    )

    with pytest.raises(ToolNotFound):
        asyncio.run(runtime.run(request))
