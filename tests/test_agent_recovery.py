from __future__ import annotations

import asyncio
import json

import pytest

from universal_agent_harness.agent_registry import UniversalAgentRegistry
from universal_agent_harness.agent_fabric import PersistentMessageBus
from universal_agent_harness.governance import AgentPermissionPolicy, AuditTrail, PermissionDenied, PermissionProfile
from universal_agent_harness.orchestrator import (
    AgentCapabilityMatcher,
    AgentOrchestrator,
    AgentRecoveryEngine,
    WorkflowStep,
    WorkflowStepResult,
)


class RecoveryService:
    def __init__(self, failures=None, review_votes=("approve", "approve")):
        self.catalog = type("Catalog", (), {"names": lambda self: tuple(
            agent.slug for agent in UniversalAgentRegistry.load().all()
        )})()
        self.failures = dict(failures or {})
        self.review_votes = list(review_votes)
        self.calls = []

    async def run(self, name, task, *, max_steps=8):
        self.calls.append((name, task))
        if name in self.failures:
            error = self.failures.pop(name)
            raise error
        if "independent recovery validation" in task:
            vote = self.review_votes.pop(0)
            return type("Result", (), {"content": json.dumps({
                "approved": vote == "approve", "findings": []
            })})()
        return type("Result", (), {"content": f"recovered by {name}", "steps": 1})()


def _setup(tmp_path, *, failures=None, policy=None, review_votes=("approve", "approve")):
    service = RecoveryService(failures=failures, review_votes=review_votes)
    registry = UniversalAgentRegistry.load()
    audit = AuditTrail(tmp_path / "recovery-audit.sqlite3")
    engine = AgentRecoveryEngine(
        agent_service=service, registry=registry,
        permission_policy=policy, audit_trail=audit if policy is not None else None,
        delegating_agent="software-architect" if policy is not None else None,
    )
    return engine, service, audit


def test_recovery_uses_alternate_specialist_and_requires_both_revalidations(tmp_path):
    engine, service, audit = _setup(tmp_path)
    step = WorkflowStep("implementation", "backend-engineer", "Implement the API")
    dependencies = {
        "architect": WorkflowStepResult("architect", "software-architect", "approved API design")
    }

    result = asyncio.run(engine.recover_step(
        step, objective="Build secure API", failure=TimeoutError("provider timeout"),
        dependency_results=dependencies,
        security_reviewer="security-architect", qa_reviewer="qa-engineer",
    ))

    assert result.recovered is True
    assert result.approved is True
    assert result.step.agent != "backend-engineer"
    assert result.step.content.startswith("recovered by ")
    assert result.validations == ("security-architect", "qa-engineer")
    assert any("approved API design" in task for _, task in service.calls)
    assert [name for name, task in service.calls if "independent recovery validation" in task] == [
        "security-architect", "qa-engineer"
    ]


def test_recovery_moves_to_next_specialist_after_transient_alternate_failure(tmp_path):
    registry = UniversalAgentRegistry.load()
    step = WorkflowStep("implementation", "backend-engineer", "Implement the API")
    excluded = {"backend-engineer", "security-architect", "qa-engineer"}
    candidates = [
        match.agent.slug for match in AgentCapabilityMatcher(registry).rank(
            "Build secure API Implement the API", limit=len(registry)
        ) if match.agent.slug not in excluded
    ]
    assert len(candidates) >= 2
    engine, _, _ = _setup(tmp_path, failures={candidates[0]: ConnectionError("temporary")})

    result = asyncio.run(engine.recover_step(
        step, objective="Build secure API", failure=TimeoutError("provider timeout"),
        security_reviewer="security-architect", qa_reviewer="qa-engineer",
        max_attempts=2,
    ))

    assert result.recovered is True
    assert result.approved is True
    assert result.attempted_agents == tuple(candidates[:2])
    assert result.step.agent == candidates[1]


def test_recovery_reviewers_must_be_independent_from_failed_agent(tmp_path):
    engine, service, _ = _setup(tmp_path)
    with pytest.raises(ValueError, match="must be distinct"):
        asyncio.run(engine.recover_step(
            WorkflowStep("implementation", "backend-engineer", "Implement the API"),
            objective="Build secure API", failure=TimeoutError("temporary"),
            security_reviewer="backend-engineer", qa_reviewer="qa-engineer",
        ))
    assert service.calls == []


def test_recovery_fails_closed_when_any_revalidation_rejects(tmp_path):
    engine, _, _ = _setup(tmp_path, review_votes=("approve", "reject"))
    result = asyncio.run(engine.recover_step(
        WorkflowStep("implementation", "backend-engineer", "Implement the API"),
        objective="Build secure API", failure=ConnectionError("temporary"),
        security_reviewer="security-architect", qa_reviewer="qa-engineer",
    ))
    assert result.recovered is True
    assert result.approved is False


def test_recovery_does_not_retry_non_retryable_failure(tmp_path):
    engine, service, _ = _setup(tmp_path)
    with pytest.raises(ValueError, match="not eligible for recovery"):
        asyncio.run(engine.recover_step(
            WorkflowStep("implementation", "backend-engineer", "Implement the API"),
            objective="Build secure API", failure=ValueError("invalid output"),
            security_reviewer="security-architect", qa_reviewer="qa-engineer",
        ))
    assert service.calls == []


def test_recovery_permission_denial_fails_closed_before_agent_runs(tmp_path):
    policy = AgentPermissionPolicy({
        "software-architect": PermissionProfile(
            allowed_agents=frozenset({"security-architect", "qa-engineer"}),
            max_delegation_depth=1,
        )
    })
    engine, service, audit = _setup(tmp_path, policy=policy)
    with pytest.raises(PermissionDenied):
        asyncio.run(engine.recover_step(
            WorkflowStep("implementation", "backend-engineer", "Implement the API"),
            objective="Build secure API", failure=TimeoutError("temporary"),
            security_reviewer="security-architect", qa_reviewer="qa-engineer",
        ))
    assert service.calls == []
    assert any(event.decision == "denied" for event in audit.list_events())


def test_recovery_attempt_budget_is_hard_bounded(tmp_path):
    engine, service, _ = _setup(tmp_path)
    with pytest.raises(ValueError, match="max_attempts"):
        asyncio.run(engine.recover_step(
            WorkflowStep("implementation", "backend-engineer", "Implement the API"),
            objective="Build secure API", failure=TimeoutError("temporary"),
            security_reviewer="security-architect", qa_reviewer="qa-engineer",
            max_attempts=99,
        ))
    assert service.calls == []



def test_checkpoint_recovery_replaces_failed_step_and_resumes_downstream(tmp_path):
    service = RecoveryService(failures={"backend-engineer": TimeoutError("provider timeout")})
    registry = UniversalAgentRegistry.load()
    bus = PersistentMessageBus(tmp_path / "resume.sqlite3")
    orchestrator = AgentOrchestrator(agent_service=service, message_bus=bus)
    recovery = AgentRecoveryEngine(agent_service=service, registry=registry)
    from universal_agent_harness.orchestrator import WorkflowPlan

    plan = WorkflowPlan("recoverable-api", (
        WorkflowStep("architecture", "software-architect", "Design API"),
        WorkflowStep("implementation", "backend-engineer", "Implement API", ("architecture",)),
        WorkflowStep("integration-test", "performance-tester", "Run integration checks", ("implementation",)),
    ))
    correlation_id = "recovery-resume-001"

    with pytest.raises(TimeoutError):
        asyncio.run(orchestrator.run(
            plan, objective="Build API", correlation_id=correlation_id, max_retries=0,
        ))

    result = asyncio.run(orchestrator.recover_and_resume(
        plan, objective="Build API", correlation_id=correlation_id,
        recovery_engine=recovery, security_reviewer="security-architect",
        qa_reviewer="qa-engineer", max_attempts=2, max_retries=0,
    ))

    assert result.recovery.recovered is True
    assert result.recovery.approved is True
    assert result.workflow is not None
    assert [item.step_id for item in result.workflow.steps] == [
        "architecture", "implementation", "integration-test"
    ]
    assert result.workflow.steps[1].agent == result.recovery.step.agent
    checkpoint = bus.load_workflow(correlation_id)
    assert checkpoint["status"] == "completed"
    assert checkpoint["steps"]["implementation"]["status"] == "completed"
    assert checkpoint["steps"]["implementation"]["error_type"] == "recovered"
    assert checkpoint["steps"]["integration-test"]["status"] == "completed"
    assert any(name == "performance-tester" for name, _ in service.calls)


def test_checkpoint_recovery_does_not_resume_when_revalidation_rejects(tmp_path):
    service = RecoveryService(
        failures={"backend-engineer": TimeoutError("provider timeout")},
        review_votes=("approve", "reject"),
    )
    registry = UniversalAgentRegistry.load()
    bus = PersistentMessageBus(tmp_path / "reject.sqlite3")
    orchestrator = AgentOrchestrator(agent_service=service, message_bus=bus)
    recovery = AgentRecoveryEngine(agent_service=service, registry=registry)
    from universal_agent_harness.orchestrator import WorkflowPlan

    plan = WorkflowPlan("recoverable-api", (
        WorkflowStep("architecture", "software-architect", "Design API"),
        WorkflowStep("implementation", "backend-engineer", "Implement API", ("architecture",)),
        WorkflowStep("integration-test", "performance-tester", "Run integration checks", ("implementation",)),
    ))
    correlation_id = "recovery-resume-rejected"

    with pytest.raises(TimeoutError):
        asyncio.run(orchestrator.run(
            plan, objective="Build API", correlation_id=correlation_id, max_retries=0,
        ))

    result = asyncio.run(orchestrator.recover_and_resume(
        plan, objective="Build API", correlation_id=correlation_id,
        recovery_engine=recovery, security_reviewer="security-architect",
        qa_reviewer="qa-engineer", max_attempts=2, max_retries=0,
    ))

    assert result.recovery.recovered is True
    assert result.recovery.approved is False
    assert result.workflow is None
    checkpoint = bus.load_workflow(correlation_id)
    assert checkpoint["steps"]["implementation"]["status"] == "failed"
    assert "integration-test" not in checkpoint["steps"]
    assert not any(name == "performance-tester" for name, _ in service.calls)


def test_checkpoint_recovery_requires_existing_failed_checkpoint(tmp_path):
    service = RecoveryService()
    registry = UniversalAgentRegistry.load()
    bus = PersistentMessageBus(tmp_path / "missing.sqlite3")
    orchestrator = AgentOrchestrator(agent_service=service, message_bus=bus)
    recovery = AgentRecoveryEngine(agent_service=service, registry=registry)
    from universal_agent_harness.orchestrator import WorkflowPlan

    plan = WorkflowPlan("recoverable-api", (
        WorkflowStep("implementation", "backend-engineer", "Implement API"),
    ))
    with pytest.raises(ValueError, match="checkpoint does not exist"):
        asyncio.run(orchestrator.recover_and_resume(
            plan, objective="Build API", correlation_id="missing-checkpoint",
            recovery_engine=recovery, security_reviewer="security-architect",
            qa_reviewer="qa-engineer",
        ))
    assert service.calls == []



def test_governed_orchestrator_rejects_ungoverned_recovery_engine(tmp_path):
    from universal_agent_harness.orchestrator import WorkflowPlan

    service = RecoveryService()
    registry = UniversalAgentRegistry.load()
    bus = PersistentMessageBus(tmp_path / "governance.sqlite3")
    audit = AuditTrail(tmp_path / "orchestrator-audit.sqlite3")
    policy = AgentPermissionPolicy({
        "software-architect": PermissionProfile(
            allowed_agents=frozenset({"backend-engineer", "security-architect", "qa-engineer"}),
            max_delegation_depth=1,
        )
    })
    orchestrator = AgentOrchestrator(
        agent_service=service, message_bus=bus,
        permission_policy=policy, audit_trail=audit,
        delegating_agent="software-architect",
    )
    recovery = AgentRecoveryEngine(agent_service=service, registry=registry)
    plan = WorkflowPlan("governed-api", (
        WorkflowStep("implementation", "backend-engineer", "Implement API"),
    ))
    plan_json = json.dumps({
        "name": plan.name,
        "steps": [{"id": "implementation", "agent": "backend-engineer",
                   "task": "Implement API", "depends_on": []}],
    }, sort_keys=True, separators=(",", ":"))
    bus.start_workflow(
        correlation_id="governed-recovery", workflow=plan.name,
        objective="Build API", plan_json=plan_json,
    )
    bus.save_workflow_step(
        correlation_id="governed-recovery", step_id="implementation",
        agent="backend-engineer", task="Implement API", status="failed",
        error_type="TimeoutError", attempts=1,
    )
    bus.finish_workflow("governed-recovery", status="failed")

    with pytest.raises(ValueError, match="same permission policy and audit trail"):
        asyncio.run(orchestrator.recover_and_resume(
            plan, objective="Build API", correlation_id="governed-recovery",
            recovery_engine=recovery, security_reviewer="security-architect",
            qa_reviewer="qa-engineer",
        ))
    assert service.calls == []
