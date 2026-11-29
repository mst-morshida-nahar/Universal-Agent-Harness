from __future__ import annotations

import asyncio

import pytest

from universal_agent_harness import runtime


class QueueProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def complete(self, messages, *, model):
        self.calls.append((messages, model))
        return self.responses.pop(0)


def make_runtime(provider):
    providers = runtime.ProviderRegistry()
    providers.register("test", provider)
    return runtime.AgentRuntime(providers=providers, tools=runtime.ToolRegistry())


def test_runtime_returns_final_provider_response():
    provider = QueueProvider([runtime.ModelResponse(content="Hello from the agent.")])
    agent_runtime = make_runtime(provider)
    request = runtime.AgentRequest(
        provider="test",
        model="test-model",
        messages=(runtime.Message(role="user", content="Say hello"),),
    )
    result = asyncio.run(agent_runtime.run(request))
    assert result.content == "Hello from the agent."
    assert result.steps == 1
    assert result.messages[-1] == runtime.Message(role="assistant", content="Hello from the agent.")
    assert provider.calls[0][1] == "test-model"


def test_runtime_executes_tool_and_returns_follow_up_response():
    provider = QueueProvider([
        runtime.ModelResponse(tool_calls=({"id": "call-1", "name": "add", "arguments": {"a": 2, "b": 3}},)),
        runtime.ModelResponse(content="The result is 5."),
    ])
    tools = runtime.ToolRegistry()
    tools.register("add", lambda a, b: a + b)
    providers = runtime.ProviderRegistry()
    providers.register("test", provider)
    agent_runtime = runtime.AgentRuntime(providers=providers, tools=tools)
    request = runtime.AgentRequest(
        provider="test",
        model="test-model",
        messages=(runtime.Message(role="user", content="Add 2 and 3"),),
    )
    result = asyncio.run(agent_runtime.run(request))
    assert result.content == "The result is 5."
    assert result.steps == 2
    assert any(message.role == "tool" and message.content == "5" for message in result.messages)


def test_runtime_rejects_unknown_provider():
    agent_runtime = runtime.AgentRuntime(providers=runtime.ProviderRegistry(), tools=runtime.ToolRegistry())
    request = runtime.AgentRequest(
        provider="missing",
        model="any",
        messages=(runtime.Message(role="user", content="Hello"),),
    )
    with pytest.raises(runtime.ProviderNotFound):
        asyncio.run(agent_runtime.run(request))


def test_runtime_stops_at_configured_model_step_limit():
    provider = QueueProvider([
        runtime.ModelResponse(tool_calls=({"id": "c1", "name": "noop", "arguments": {}},)),
        runtime.ModelResponse(tool_calls=({"id": "c2", "name": "noop", "arguments": {}},)),
    ])
    tools = runtime.ToolRegistry()
    tools.register("noop", lambda: "ok")
    providers = runtime.ProviderRegistry()
    providers.register("test", provider)
    agent_runtime = runtime.AgentRuntime(providers=providers, tools=tools)
    request = runtime.AgentRequest(
        provider="test",
        model="test-model",
        messages=(runtime.Message(role="user", content="Keep going"),),
        max_steps=1,
    )
    with pytest.raises(runtime.MaxStepsExceeded):
        asyncio.run(agent_runtime.run(request))


def test_runtime_rejects_unknown_tool_instead_of_silently_skipping():
    provider = QueueProvider([
        runtime.ModelResponse(tool_calls=({"id": "c1", "name": "not-registered", "arguments": {}},))
    ])
    agent_runtime = make_runtime(provider)
    request = runtime.AgentRequest(
        provider="test",
        model="test-model",
        messages=(runtime.Message(role="user", content="Use a tool"),),
    )
    with pytest.raises(runtime.ToolNotFound):
        asyncio.run(agent_runtime.run(request))
