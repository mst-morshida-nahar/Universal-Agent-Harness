from __future__ import annotations

import asyncio
import json

import pytest

from universal_agent_harness.agent_registry import UniversalAgentRegistry
from universal_agent_harness.governance import (
    AgentPermissionPolicy,
    AuditTrail,
    PermissionDenied,
    PermissionProfile,
)
from universal_agent_harness.orchestrator import (
    AgentTeamRole,
    DynamicAgentTeamEngine,
)
from universal_agent_harness.runtime import AgentResult, Message


class TeamService:
    def __init__(self, votes):
        self.catalog = type("Catalog", (), {"names": lambda self: tuple(
            agent.slug for agent in UniversalAgentRegistry.load().all()
        )})()
        self.votes = list(votes)
        self.calls = []
        self.active = 0
        self.max_active = 0

    async def run(self, name, task, *, max_steps=8):
        self.calls.append((name, task))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            payload = self.votes.pop(0)
            content = json.dumps(payload)
            return AgentResult(
                content=content,
                messages=(Message(role="assistant", content=content),),
                steps=1,
            )
        finally:
            self.active -= 1


def _votes(*choices):
    return [
        {"vote": choice, "rationale": f"reason-{index}",
         "evidence": [f"evidence-{index}"]}
        for index, choice in enumerate(choices)
    ]


def test_team_formation_assigns_distinct_specialists_to_required_roles():
    registry = UniversalAgentRegistry.load()
    engine = DynamicAgentTeamEngine(
        agent_service=TeamService([]), registry=registry
    )

    team = engine.form_team(
        "Design and deliver a secure API with automated tests",
        roles=(
            AgentTeamRole.ARCHITECT,
            AgentTeamRole.IMPLEMENTER,
            AgentTeamRole.SECURITY_REVIEWER,
            AgentTeamRole.QA_REVIEWER,
        ),
    )

    assert tuple(member.role for member in team.members) == (
        AgentTeamRole.ARCHITECT,
        AgentTeamRole.IMPLEMENTER,
        AgentTeamRole.SECURITY_REVIEWER,
        AgentTeamRole.QA_REVIEWER,
    )
    assert len({member.agent.slug for member in team.members}) == 4
    assert all(member.score > 0 for member in team.members)
    assert team.correlation_id


def test_team_formation_rejects_duplicate_or_oversized_role_requests():
    engine = DynamicAgentTeamEngine(
        agent_service=TeamService([]), registry=UniversalAgentRegistry.load()
    )
    with pytest.raises(ValueError, match="unique"):
        engine.form_team("Build safely", roles=(
            AgentTeamRole.ARCHITECT, AgentTeamRole.ARCHITECT,
        ))
    with pytest.raises(ValueError, match="max_members"):
        engine.form_team("Build safely", max_members=0)


def test_consensus_requires_quorum_and_threshold():
    service = TeamService(_votes("approve", "approve", "reject", "approve"))
    engine = DynamicAgentTeamEngine(
        agent_service=service, registry=UniversalAgentRegistry.load()
    )
    team = engine.form_team("Build a secure API")

    result = asyncio.run(engine.build_consensus(
        team, "Is this design ready?", min_votes=3, threshold=0.67
    ))

    assert result.consensus is True
    assert result.outcome == "approve"
    assert result.approval_ratio == pytest.approx(0.75)
    assert result.quorum_met is True
    assert len(result.votes) == 4


def test_consensus_does_not_force_decision_when_votes_tie():
    service = TeamService(_votes("approve", "reject", "approve", "reject"))
    engine = DynamicAgentTeamEngine(
        agent_service=service, registry=UniversalAgentRegistry.load()
    )
    team = engine.form_team("Build a secure API")

    result = asyncio.run(engine.build_consensus(
        team, "Should we proceed?", min_votes=4, threshold=0.67
    ))

    assert result.consensus is False
    assert result.outcome == "no_consensus"
    assert result.approval_ratio == pytest.approx(0.5)


def test_consensus_fails_closed_on_malformed_vote():
    service = TeamService([{"vote": "maybe", "rationale": "unclear", "evidence": []}])
    engine = DynamicAgentTeamEngine(
        agent_service=service, registry=UniversalAgentRegistry.load()
    )
    team = engine.form_team("Build a secure API")

    with pytest.raises(ValueError, match="vote response"):
        asyncio.run(engine.build_consensus(team, "Is it safe?"))


def test_consensus_limits_parallel_model_calls():
    service = TeamService(_votes("approve", "approve", "approve", "approve"))
    engine = DynamicAgentTeamEngine(
        agent_service=service, registry=UniversalAgentRegistry.load()
    )
    team = engine.form_team("Build a secure API")

    result = asyncio.run(engine.build_consensus(
        team, "Is it ready?", max_parallel=2
    ))

    assert result.consensus is True
    assert service.max_active <= 2


def test_governed_team_consensus_checks_all_delegations_before_voting(tmp_path):
    service = TeamService(_votes("approve", "approve", "approve", "approve"))
    audit = AuditTrail(tmp_path / "team-audit.sqlite3")
    engine = DynamicAgentTeamEngine(
        agent_service=service,
        registry=UniversalAgentRegistry.load(),
        permission_policy=AgentPermissionPolicy({
            "software-architect": PermissionProfile(
                allowed_agents=frozenset(), max_delegation_depth=0
            )
        }),
        audit_trail=audit,
        delegating_agent="software-architect",
    )
    team = engine.form_team("Build a secure API")

    with pytest.raises(PermissionDenied, match="delegation"):
        asyncio.run(engine.build_consensus(team, "Is it ready?"))

    assert service.calls == []
    events = audit.list_events(correlation_id=team.correlation_id)
    assert events[-1].decision == "denied"
