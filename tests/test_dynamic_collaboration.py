from __future__ import annotations

import asyncio
import json

import pytest

from universal_agent_harness.agent_fabric import PersistentMessageBus
from universal_agent_harness.agent_registry import UniversalAgentRegistry
from universal_agent_harness.governance import (
    AgentPermissionPolicy,
    AuditTrail,
    PermissionDenied,
    PermissionProfile,
)
from universal_agent_harness.orchestrator import (
    AgentOrchestrator,
    DynamicWorkflowPlanner,
    WorkflowPlan,
    WorkflowStep,
)
from universal_agent_harness.runtime import AgentResult, Message


def test_capability_matcher_ranks_security_specialist_for_security_work():
    from universal_agent_harness.orchestrator import AgentCapabilityMatcher

    matcher = AgentCapabilityMatcher(UniversalAgentRegistry.load())

    matches = matcher.rank(
        "Perform threat modeling, security architecture, and access-control review",
        limit=5,
    )

    assert matches
    assert matches[0].agent.slug == "security-architect"
    assert matches[0].score > 0
    assert "security_architect_architecture" in matches[0].matched_capabilities


def test_capability_matcher_is_deterministic_and_rejects_invalid_limit():
    from universal_agent_harness.orchestrator import AgentCapabilityMatcher

    matcher = AgentCapabilityMatcher(UniversalAgentRegistry.load())
    query = "database schema migration and query optimization"

    assert matcher.rank(query, limit=4) == matcher.rank(query, limit=4)
    with pytest.raises(ValueError, match="limit"):
        matcher.rank(query, limit=0)


def test_dynamic_planner_requires_an_explicit_reviewer_when_review_is_requested():
    class Catalog:
        def names(self):
            return ("planner", "reviewer", "coder")

    class Service:
        catalog = Catalog()

        async def run(self, name, task, *, max_steps=8):
            plan = {"name": "safe-plan", "steps": [
                {"id": "build", "agent": "coder", "task": "Build feature", "depends_on": []}
            ]}
            return AgentResult(
                content=json.dumps(plan),
                messages=(Message(role="assistant", content=json.dumps(plan)),),
                steps=1,
            )

    planner = DynamicWorkflowPlanner(agent_service=Service())
    with pytest.raises(ValueError, match="reviewer"):
        asyncio.run(planner.create_plan("Build feature", require_review=True))


def test_dynamic_planner_rejects_a_plan_when_independent_reviewer_finds_issues():
    class Catalog:
        def names(self):
            return ("planner", "reviewer", "coder")

    class Service:
        catalog = Catalog()

        def __init__(self):
            self.calls = []

        async def run(self, name, task, *, max_steps=8):
            self.calls.append(name)
            if name == "planner":
                payload = {"name": "unsafe-plan", "steps": [
                    {"id": "build", "agent": "coder", "task": "Build feature", "depends_on": []}
                ]}
            else:
                payload = {"approved": False, "findings": ["Missing security review"]}
            content = json.dumps(payload)
            return AgentResult(
                content=content,
                messages=(Message(role="assistant", content=content),),
                steps=1,
            )

    service = Service()
    planner = DynamicWorkflowPlanner(
        agent_service=service, reviewer_agent="reviewer"
    )

    with pytest.raises(ValueError, match="review"):
        asyncio.run(planner.create_plan("Build feature", require_review=True))

    assert service.calls == ["planner", "reviewer"]


def test_dynamic_planner_accepts_reviewed_plan_and_records_audit(tmp_path):
    class Catalog:
        def names(self):
            return ("planner", "reviewer", "coder")

    class Service:
        catalog = Catalog()

        async def run(self, name, task, *, max_steps=8):
            payload = (
                {"name": "reviewed-plan", "steps": [
                    {"id": "build", "agent": "coder", "task": "Build feature", "depends_on": []}
                ]}
                if name == "planner"
                else {"approved": True, "findings": []}
            )
            content = json.dumps(payload)
            return AgentResult(
                content=content,
                messages=(Message(role="assistant", content=content),),
                steps=1,
            )

    audit = AuditTrail(tmp_path / "audit.sqlite3")
    planner = DynamicWorkflowPlanner(
        agent_service=Service(), reviewer_agent="reviewer", audit_trail=audit
    )

    plan = asyncio.run(
        planner.create_plan("Build feature", require_review=True)
    )

    assert plan.name == "reviewed-plan"
    events = audit.list_events()
    assert any(event.action == "workflow_plan" and event.decision == "allowed" for event in events)
    assert any(event.action == "workflow_plan_review" and event.decision == "allowed" for event in events)


def test_orchestrator_enforces_delegation_policy_before_any_agent_runs(tmp_path):
    class RecordingService:
        def __init__(self):
            self.calls = []

        async def run(self, name, task, *, max_steps=8):
            self.calls.append(name)
            return AgentResult(
                content="done",
                messages=(Message(role="assistant", content="done"),),
                steps=1,
            )

    service = RecordingService()
    audit = AuditTrail(tmp_path / "audit.sqlite3")
    policy = AgentPermissionPolicy({
        "software-architect": PermissionProfile(
            allowed_agents=frozenset({"backend-engineer"}),
            max_delegation_depth=1,
        )
    })
    orchestrator = AgentOrchestrator(
        agent_service=service,
        message_bus=PersistentMessageBus(tmp_path / "messages.sqlite3"),
        permission_policy=policy,
        audit_trail=audit,
        delegating_agent="software-architect",
    )
    plan = WorkflowPlan(
        name="blocked-plan",
        steps=(WorkflowStep(id="security", agent="security-architect", task="Review security"),),
    )

    with pytest.raises(PermissionDenied, match="delegation"):
        asyncio.run(orchestrator.run(plan, objective="Review the system"))

    assert service.calls == []
    events = audit.list_events()
    assert events[-1].decision == "denied"
    assert events[-1].action == "workflow_delegate:security-architect"


def test_orchestrator_audits_allowed_delegation_and_step_completion(tmp_path):
    class RecordingService:
        async def run(self, name, task, *, max_steps=8):
            return AgentResult(
                content="implemented",
                messages=(Message(role="assistant", content="implemented"),),
                steps=1,
            )

    audit = AuditTrail(tmp_path / "audit.sqlite3")
    policy = AgentPermissionPolicy({
        "software-architect": PermissionProfile(
            allowed_agents=frozenset({"backend-engineer"}),
            max_delegation_depth=1,
        )
    })
    orchestrator = AgentOrchestrator(
        agent_service=RecordingService(),
        message_bus=PersistentMessageBus(tmp_path / "messages.sqlite3"),
        permission_policy=policy,
        audit_trail=audit,
        delegating_agent="software-architect",
    )
    plan = WorkflowPlan(
        name="allowed-plan",
        steps=(WorkflowStep(id="build", agent="backend-engineer", task="Implement"),),
    )

    result = asyncio.run(orchestrator.run(plan, objective="Implement safely"))

    events = audit.list_events(correlation_id=result.correlation_id)
    assert any(event.action == "workflow_delegate:backend-engineer" and event.decision == "allowed" for event in events)
    assert any(event.action == "workflow_step:build" and event.decision == "allowed" for event in events)
