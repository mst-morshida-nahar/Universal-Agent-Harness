from __future__ import annotations

import asyncio
import json

import pytest

from universal_agent_harness.agent_registry import UniversalAgentRegistry
from universal_agent_harness.governance import AgentPermissionPolicy, AuditTrail, PermissionDenied, PermissionProfile
from universal_agent_harness.orchestrator import (
    AgentCapabilityMatcher,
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
