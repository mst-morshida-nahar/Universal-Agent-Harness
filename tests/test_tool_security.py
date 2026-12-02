from __future__ import annotations

import asyncio

import pytest

from universal_agent_harness.runtime import (
    AgentRequest, AgentRuntime, ModelResponse, ProviderRegistry, ToolApprovalRequired,
    ToolArgumentError, ToolCall, ToolRegistry,
)


class ToolCallingProvider:
    def __init__(self, calls):
        self.calls = list(calls)
        self.advertised_tools = []

    async def complete(self, messages, *, model, tools=None):
        self.advertised_tools.append(tuple(tools or ()))
        return self.calls.pop(0)


def make_runtime(provider, tools):
    providers = ProviderRegistry()
    providers.register("test", provider)
    return AgentRuntime(providers=providers, tools=tools)


def test_runtime_advertises_registered_tool_schema_to_provider():
    tools = ToolRegistry()
    tools.register(
        "lookup_account",
        lambda account_id: {"account_id": account_id},
        description="Read an account summary",
        parameters={
            "type": "object",
            "properties": {"account_id": {"type": "string"}},
            "required": ["account_id"],
            "additionalProperties": False,
        },
    )
    provider = ToolCallingProvider([ModelResponse(content="done")])
    result = asyncio.run(make_runtime(provider, tools).run(AgentRequest(
        provider="test", model="mock", messages=(),
    )))
    assert result.content == "done"
    assert provider.advertised_tools == [({
        "type": "function",
        "function": {
            "name": "lookup_account",
            "description": "Read an account summary",
            "parameters": {
                "type": "object",
                "properties": {"account_id": {"type": "string"}},
                "required": ["account_id"],
                "additionalProperties": False,
            },
        },
    },)]


def test_runtime_rejects_invalid_tool_arguments_before_handler_runs():
    executed = []
    tools = ToolRegistry()
    tools.register(
        "delete_record",
        lambda record_id: executed.append(record_id),
        description="Delete a record",
        parameters={
            "type": "object",
            "properties": {"record_id": {"type": "string"}},
            "required": ["record_id"],
            "additionalProperties": False,
        },
    )
    provider = ToolCallingProvider([
        ModelResponse(tool_calls=(ToolCall("c1", "delete_record", {"record_id": "x", "force": True}),))
    ])
    with pytest.raises(ToolArgumentError):
        asyncio.run(make_runtime(provider, tools).run(AgentRequest(
            provider="test", model="mock", messages=(),
        )))
    assert executed == []


def test_side_effecting_tool_requires_explicit_approval():
    executed = []
    tools = ToolRegistry()
    tools.register(
        "publish_release",
        lambda version: executed.append(version),
        description="Publish a release",
        parameters={
            "type": "object",
            "properties": {"version": {"type": "string"}},
            "required": ["version"],
            "additionalProperties": False,
        },
        requires_approval=True,
    )
    with pytest.raises(ToolApprovalRequired):
        asyncio.run(tools.execute(ToolCall("c1", "publish_release", {"version": "1.2.0"})))
    assert executed == []


def test_approved_tool_runs_and_rejects_denied_approval():
    executed = []
    tools = ToolRegistry(approval_handler=lambda call, definition: call.name == "publish_release")
    tools.register(
        "publish_release",
        lambda version: executed.append(version) or "published",
        description="Publish a release",
        parameters={
            "type": "object",
            "properties": {"version": {"type": "string"}},
            "required": ["version"],
            "additionalProperties": False,
        },
        requires_approval=True,
    )
    assert asyncio.run(tools.execute(
        ToolCall("c1", "publish_release", {"version": "1.2.0"})
    )) == "published"
    assert executed == ["1.2.0"]


def test_tool_schema_rejects_unknown_json_schema_type():
    tools = ToolRegistry()
    with pytest.raises(ValueError, match="JSON Schema"):
        tools.register(
            "bad",
            lambda: None,
            parameters={"type": "javascript", "properties": {}},
        )



def test_denied_approval_never_invokes_side_effecting_handler():
    executed = []
    tools = ToolRegistry(approval_handler=lambda call, definition: False)
    tools.register(
        "deploy_production",
        lambda environment: executed.append(environment),
        description="Deploy to production",
        parameters={
            "type": "object",
            "properties": {"environment": {"type": "string"}},
            "required": ["environment"],
            "additionalProperties": False,
        },
        requires_approval=True,
    )
    with pytest.raises(ToolApprovalRequired):
        asyncio.run(tools.execute(
            ToolCall("c2", "deploy_production", {"environment": "production"})
        ))
    assert executed == []
