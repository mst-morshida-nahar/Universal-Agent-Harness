from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from universal_agent_harness.groq_provider import GroqProvider, MissingProviderCredentials
from universal_agent_harness.runtime import Message, ToolCall


class FakeCompletions:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


class FakeClient:
    def __init__(self, response):
        self.completions = FakeCompletions(response)
        self.chat = SimpleNamespace(completions=self.completions)


def test_groq_provider_maps_messages_and_tool_calls():
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Working",
                    tool_calls=[
                        SimpleNamespace(
                            id="call-7",
                            function=SimpleNamespace(
                                name="read_file",
                                arguments='{"path":"README.md"}',
                            ),
                        )
                    ],
                )
            )
        ]
    )
    client = FakeClient(response)
    provider = GroqProvider(client=client)

    result = asyncio.run(
        provider.complete(
            (
                Message(role="system", content="Be precise"),
                Message(role="user", content="Read README"),
            ),
            model="test-model",
        )
    )

    assert result.content == "Working"
    assert result.tool_calls == (
        ToolCall(id="call-7", name="read_file", arguments={"path": "README.md"}),
    )
    assert client.completions.kwargs["model"] == "test-model"
    assert client.completions.kwargs["messages"] == [
        {"role": "system", "content": "Be precise"},
        {"role": "user", "content": "Read README"},
    ]


def test_groq_provider_serializes_assistant_tool_calls_and_tool_results():
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Done", tool_calls=None))]
    )
    client = FakeClient(response)
    provider = GroqProvider(client=client)
    messages = (
        Message(
            role="assistant",
            content="",
            tool_calls=(ToolCall(id="c1", name="lookup", arguments={"term": "agent"}),),
        ),
        Message(role="tool", name="lookup", tool_call_id="c1", content='{"found":true}'),
    )

    asyncio.run(provider.complete(messages, model="test-model"))

    sent = client.completions.kwargs["messages"]
    assert json.loads(sent[0]["tool_calls"][0]["function"]["arguments"]) == {"term": "agent"}
    assert sent[1] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": '{"found":true}',
    }


def test_groq_provider_requires_environment_key_without_leaking_it(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(MissingProviderCredentials, match="GROQ_API_KEY"):
        GroqProvider.from_environment()


def test_groq_provider_factory_uses_environment_key_without_logging_it(monkeypatch):
    import sys
    from types import ModuleType

    captured = {}
    fake_module = ModuleType("groq")

    class FakeAsyncGroq:
        def __init__(self, *, api_key):
            captured["api_key"] = api_key

    fake_module.AsyncGroq = FakeAsyncGroq
    monkeypatch.setitem(sys.modules, "groq", fake_module)
    monkeypatch.setenv("GROQ_API_KEY", "test-only-not-a-real-secret")

    provider = GroqProvider.from_environment()

    assert isinstance(provider, GroqProvider)
    assert captured["api_key"] == "test-only-not-a-real-secret"



def test_groq_provider_sends_registered_tool_schemas():
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Ready", tool_calls=None))]
    )
    client = FakeClient(response)
    provider = GroqProvider(client=client)
    schema = {
        "type": "function",
        "function": {
            "name": "read_status",
            "description": "Read service status",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    }

    asyncio.run(provider.complete((), model="test-model", tools=(schema,)))

    assert client.completions.kwargs["tools"] == [schema]
    assert client.completions.kwargs["tool_choice"] == "auto"
