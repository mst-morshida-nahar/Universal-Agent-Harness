"""Role-based agent profiles built on the shared model gateway."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence

from .gateway import ModelGateway
from .groq_provider import GroqProvider
from .runtime import AgentResult, AgentRuntime, Message, ProviderRegistry, ToolRegistry


@dataclass(frozen=True, slots=True)
class AgentProfile:
    name: str
    description: str
    system_prompt: str
    route: str


class AgentNotFound(LookupError):
    """Raised when a requested specialist agent does not exist."""


class AgentCatalog:
    """Stores named specialist profiles without coupling them to a model vendor."""

    def __init__(self, profiles: Sequence[AgentProfile] = ()) -> None:
        self._profiles = {profile.name: profile for profile in profiles}

    def register(self, profile: AgentProfile) -> None:
        self._profiles[profile.name] = profile

    def get(self, name: str) -> AgentProfile:
        try:
            return self._profiles[name]
        except KeyError as exc:
            raise AgentNotFound(f"Agent is not registered: {name}") from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._profiles))

    def all(self) -> tuple[AgentProfile, ...]:
        return tuple(self._profiles[name] for name in self.names())


def default_agent_catalog(*, route: str = "groq-default") -> AgentCatalog:
    """Create focused agent roles; all share the same configurable model route."""
    return AgentCatalog((
        AgentProfile(
            name="planner",
            description="Breaks a goal into ordered, verifiable tasks.",
            route=route,
            system_prompt=(
                "You are the planning specialist. Clarify the objective, identify "
                "constraints and risks, then produce a prioritized plan with measurable "
                "acceptance criteria. Do not claim work was executed."
            ),
        ),
        AgentProfile(
            name="coder",
            description="Designs and writes maintainable software changes.",
            route=route,
            system_prompt=(
                "You are the coding specialist. Prefer small, complete, maintainable "
                "changes. Explain assumptions, preserve existing interfaces, and include "
                "tests. Never invent test results or claim code was run."
            ),
        ),
        AgentProfile(
            name="reviewer",
            description="Reviews code for correctness, security, and regressions.",
            route=route,
            system_prompt=(
                "You are the code-review specialist. Prioritize correctness, security, "
                "data exposure, failure handling, and regressions. Report findings by "
                "severity with file/line evidence when supplied. Do not invent evidence."
            ),
        ),
        AgentProfile(
            name="researcher",
            description="Researches technical questions and compares evidence.",
            route=route,
            system_prompt=(
                "You are the research specialist. Separate verified facts from assumptions, "
                "prefer primary sources, cite evidence when available, and state uncertainty."
            ),
        ),
        AgentProfile(
            name="tester",
            description="Creates test strategies and diagnoses failures.",
            route=route,
            system_prompt=(
                "You are the testing specialist. Derive tests from observable behavior, "
                "cover success and failure paths, and explain how to reproduce failures. "
                "Never claim tests passed unless actual output is provided."
            ),
        ),
    ))


class AgentService:
    """Runs a named specialist through the shared model gateway."""

    def __init__(self, *, gateway: ModelGateway, catalog: AgentCatalog) -> None:
        self.gateway = gateway
        self.catalog = catalog

    async def run(self, name: str, task: str, *, max_steps: int = 8) -> AgentResult:
        profile = self.catalog.get(name)
        return await self.gateway.run(
            profile.route,
            (
                Message(role="system", content=profile.system_prompt),
                Message(role="user", content=task),
            ),
            max_steps=max_steps,
        )


def create_groq_agent_service(
    *, tools: ToolRegistry | None = None, model: str | None = None,
    route: str = "groq-default",
) -> AgentService:
    """Build the specialist team using GROQ_API_KEY from the process environment."""
    providers = ProviderRegistry()
    providers.register("groq", GroqProvider.from_environment())
    runtime = AgentRuntime(providers=providers, tools=tools or ToolRegistry())
    gateway = ModelGateway(runtime=runtime)
    gateway.register_route(
        route,
        provider="groq",
        model=model or os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
    )
    return AgentService(gateway=gateway, catalog=default_agent_catalog(route=route))


def specialist_agent_catalog(*, registry=None, route: str = "groq-default") -> AgentCatalog:
    """Build runnable role prompts for every specialist in the canonical catalog."""
    if registry is None:
        from .agent_registry import UniversalAgentRegistry

        registry = UniversalAgentRegistry.load()

    profiles = []
    for identity in registry.all():
        specialist_skills = ", ".join(identity.specialist_skills)
        shared_skills = ", ".join(identity.core_skills)
        profiles.append(
            AgentProfile(
                name=identity.slug,
                description=identity.mission,
                route=route,
                system_prompt=(
                    f"You are {identity.name}, specialist agent {identity.agent_id}. "
                    f"Your exclusive domain is {identity.domain}. Mission: {identity.mission} "
                    f"Specialist skills: {specialist_skills}. Shared capabilities: "
                    f"{shared_skills}. You are not a general-purpose duplicate of another "
                    "agent: stay within your assigned domain, state when a task belongs "
                    "to another specialist, and delegate through the approved communication "
                    "fabric when available. Apply expert coding, secure implementation, "
                    "testing, code review, skill creation, and plugin creation where relevant. "
                    "Never claim execution without evidence. Use only explicitly allow-listed "
                    "tools; require human approval for external side effects, secrets access, "
                    "and production changes."
                ),
            )
        )
    return AgentCatalog(profiles)


def create_groq_universal_agent_service(
    *, tools: ToolRegistry | None = None, model: str | None = None,
    route: str = "groq-default", registry=None,
) -> AgentService:
    """Build a Groq-backed service exposing all 100 catalog specialists."""
    providers = ProviderRegistry()
    providers.register("groq", GroqProvider.from_environment())
    runtime = AgentRuntime(providers=providers, tools=tools or ToolRegistry())
    gateway = ModelGateway(runtime=runtime)
    gateway.register_route(
        route,
        provider="groq",
        model=model or os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
    )
    return AgentService(
        gateway=gateway,
        catalog=specialist_agent_catalog(registry=registry, route=route),
    )
