from __future__ import annotations

import asyncio

import pytest

from universal_agent_harness.governance import (
    AgentPermissionPolicy, AuditTrail, PermissionDenied, PermissionProfile,
)
from universal_agent_harness.runtime import (
    AgentRequest, AgentRuntime, ModelResponse, ProviderRegistry, ToolCall, ToolRegistry,
)


class ToolProvider:
    def __init__(self, response):
        self.responses = list(response) if isinstance(response, list) else [response]
        self.advertised = []

    async def complete(self, messages, *, model, tools=None):
        self.advertised.append(tuple(tools or ()))
        return self.responses.pop(0)


def make_runtime(provider, tools, policy, audit):
    providers = ProviderRegistry()
    providers.register("mock", provider)
    return AgentRuntime(
        providers=providers, tools=tools,
        permission_policy=policy, audit_trail=audit,
    )


def test_native_runtime_filters_tool_schemas_and_enforces_agent_allowlist(tmp_path):
    import json

    calls = []
    tools = ToolRegistry()
    tools.register("read_repo", lambda: calls.append("read") or "ok")
    tools.register("delete_repo", lambda: calls.append("delete") or "deleted")
    policy = AgentPermissionPolicy({
        "software-architect": PermissionProfile(allowed_tools=frozenset({"read_repo"})),
    })
    audit = AuditTrail(tmp_path / "audit.sqlite3")
    provider = ToolProvider(ModelResponse(content="finished"))

    result = asyncio.run(make_runtime(provider, tools, policy, audit).run(AgentRequest(
        provider="mock", model="test", messages=(), agent_id="software-architect",
        correlation_id="native-1",
    )))

    assert result.content == "finished"
    advertised = [schema["function"]["name"] for schema in provider.advertised[0]]
    assert advertised == ["read_repo"]


def test_native_runtime_denies_model_requested_tool_even_if_registered(tmp_path):
    calls = []
    tools = ToolRegistry()
    tools.register("delete_repo", lambda: calls.append("delete") or "deleted")
    policy = AgentPermissionPolicy({
        "software-architect": PermissionProfile(allowed_tools=frozenset()),
    })
    audit = AuditTrail(tmp_path / "audit.sqlite3")
    provider = ToolProvider(ModelResponse(tool_calls=(
        ToolCall("tc1", "delete_repo", {}),
    )))

    with pytest.raises(PermissionDenied):
        asyncio.run(make_runtime(provider, tools, policy, audit).run(AgentRequest(
            provider="mock", model="test", messages=(), agent_id="software-architect",
            correlation_id="native-2",
        )))

    assert calls == []
    events = audit.list_events(correlation_id="native-2")
    assert len(events) == 1 and events[0].decision == "denied"


def test_native_runtime_fails_closed_when_agent_identity_missing(tmp_path):
    tools = ToolRegistry()
    tools.register("read_repo", lambda: "ok")
    policy = AgentPermissionPolicy({
        "software-architect": PermissionProfile(allowed_tools=frozenset({"read_repo"})),
    })
    audit = AuditTrail(tmp_path / "audit.sqlite3")
    provider = ToolProvider(ModelResponse(content="finished"))

    with pytest.raises(PermissionDenied):
        asyncio.run(make_runtime(provider, tools, policy, audit).run(AgentRequest(
            provider="mock", model="test", messages=(),
        )))


def test_native_runtime_audits_tool_execution_and_rejects_unknown_agent(tmp_path):
    calls = []
    tools = ToolRegistry()
    tools.register("read_repo", lambda: calls.append(True) or "ok")
    policy = AgentPermissionPolicy({
        "software-architect": PermissionProfile(allowed_tools=frozenset({"read_repo"})),
    })
    audit = AuditTrail(tmp_path / "audit.sqlite3")
    provider = ToolProvider(ModelResponse(tool_calls=(ToolCall("tc2", "read_repo", {}),)))

    with pytest.raises(PermissionDenied):
        asyncio.run(make_runtime(provider, tools, policy, audit).run(AgentRequest(
            provider="mock", model="test", messages=(), agent_id="unknown-agent",
            correlation_id="native-3",
        )))

    assert calls == []
    assert audit.list_events(correlation_id="native-3")[0].decision == "denied"


def test_native_runtime_executes_allowed_tool_and_records_audit(tmp_path):
    calls = []
    tools = ToolRegistry()
    tools.register("read_repo", lambda: calls.append("read") or "source")
    policy = AgentPermissionPolicy({
        "software-architect": PermissionProfile(allowed_tools=frozenset({"read_repo"})),
    })
    audit = AuditTrail(tmp_path / "audit.sqlite3")
    provider = ToolProvider([
        ModelResponse(tool_calls=(ToolCall("tc3", "read_repo", {}),)),
        ModelResponse(content="analysis complete"),
    ])

    result = asyncio.run(make_runtime(provider, tools, policy, audit).run(AgentRequest(
        provider="mock", model="test", messages=(), agent_id="software-architect",
        correlation_id="native-4",
    )))

    assert calls == ["read"]
    assert result.content == "analysis complete"
    events = audit.list_events(correlation_id="native-4")
    assert len(events) == 1
    assert events[0].action == "tool:read_repo"
    assert events[0].decision == "allowed"


def test_tool_registry_refuses_silent_duplicate_registration():
    tools = ToolRegistry()
    tools.register("same_name", lambda: "first")
    with pytest.raises(ValueError, match="already registered"):
        tools.register("same_name", lambda: "replacement")
    assert tools.names() == ("same_name",)
