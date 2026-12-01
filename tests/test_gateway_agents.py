from __future__ import annotations

import asyncio

import pytest

from universal_agent_harness.agents import AgentService, default_agent_catalog
from universal_agent_harness.gateway import ModelGateway, ModelRouteNotFound
from universal_agent_harness.runtime import (
    AgentRuntime,
    Message,
    ModelResponse,
    ProviderRegistry,
    ToolRegistry,
)


class RecordingProvider:
    def __init__(self):
        self.messages = []
        self.models = []

    async def complete(self, messages, *, model):
        self.messages.append(tuple(messages))
        self.models.append(model)
        return ModelResponse(content="Agent output")


def make_gateway(provider):
    providers = ProviderRegistry()
    providers.register("test-provider", provider)
    return ModelGateway(
        runtime=AgentRuntime(providers=providers, tools=ToolRegistry())
    )


def test_gateway_routes_alias_to_provider_and_model():
    provider = RecordingProvider()
    gateway = make_gateway(provider)
    gateway.register_route("fast", provider="test-provider", model="mock-model")

    result = asyncio.run(
        gateway.run("fast", (Message(role="user", content="hello"),))
    )

    assert result.content == "Agent output"
    assert provider.models == ["mock-model"]


def test_gateway_rejects_unknown_route():
    gateway = make_gateway(RecordingProvider())

    with pytest.raises(ModelRouteNotFound):
        asyncio.run(gateway.run("not-configured", (Message(role="user", content="hi"),)))


def test_default_agent_catalog_contains_core_roles():
    catalog = default_agent_catalog(route="groq-default")

    assert set(catalog.names()) == {"planner", "coder", "reviewer", "researcher", "tester"}
    assert all(profile.route == "groq-default" for profile in catalog.all())


def test_agent_service_builds_role_prompt_and_executes_through_gateway():
    provider = RecordingProvider()
    gateway = make_gateway(provider)
    gateway.register_route("groq-default", provider="test-provider", model="mock-model")
    service = AgentService(gateway=gateway, catalog=default_agent_catalog())

    result = asyncio.run(service.run("reviewer", "Review this patch"))

    assert result.content == "Agent output"
    assert provider.messages[0][0].role == "system"
    assert "review" in provider.messages[0][0].content.lower()
    assert provider.messages[0][1] == Message(role="user", content="Review this patch")


def test_universal_specialist_catalog_exposes_all_100_unique_profiles():
    from universal_agent_harness.agent_registry import UniversalAgentRegistry
    from universal_agent_harness.agents import specialist_agent_catalog

    catalog = specialist_agent_catalog(
        registry=UniversalAgentRegistry.load(), route="local-default"
    )

    assert len(catalog.all()) == 100
    assert len(set(catalog.names())) == 100
    assert "software-architect" in catalog.names()
    assert "security-architect" in catalog.names()
    assert "expert_coding" in catalog.get("software-architect").system_prompt
    assert "software_architect_architecture" in catalog.get("software-architect").system_prompt
    assert catalog.get("software-architect").system_prompt != catalog.get("security-architect").system_prompt
