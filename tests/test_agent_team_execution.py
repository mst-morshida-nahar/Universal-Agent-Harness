from __future__ import annotations

import asyncio
import json

from universal_agent_harness.agent_fabric import PersistentMessageBus
from universal_agent_harness.agent_registry import UniversalAgentRegistry
from universal_agent_harness.orchestrator import (
    AgentOrchestrator,
    AgentTeamExecutionEngine,
    AgentTeamRole,
    DynamicAgentTeamEngine,
)
from universal_agent_harness.runtime import AgentResult, Message


class ExecutionService:
    def __init__(self, vote_rounds):
        self.catalog = type("Catalog", (), {"names": lambda self: tuple(
            agent.slug for agent in UniversalAgentRegistry.load().all()
        )})()
        self.vote_rounds = [list(round_votes) for round_votes in vote_rounds]
        self.vote_index = 0
        self.calls = []

    async def run(self, name, task, *, max_steps=8):
        self.calls.append((name, task))
        if "Return ONLY strict JSON" in task:
            round_index = min(self.vote_index, len(self.vote_rounds) - 1)
            response = self.vote_rounds[round_index].pop(0)
            if not self.vote_rounds[round_index]:
                self.vote_index += 1
            content = json.dumps(response)
        else:
            content = f"artifact from {name}"
        return AgentResult(
            content=content,
            messages=(Message(role="assistant", content=content),),
            steps=1,
        )


def _round(*votes):
    return [
        {"vote": vote, "rationale": f"reason-{i}", "evidence": [f"evidence-{i}"]}
        for i, vote in enumerate(votes)
    ]


def _system(tmp_path, vote_rounds):
    service = ExecutionService(vote_rounds)
    registry = UniversalAgentRegistry.load()
    teams = DynamicAgentTeamEngine(agent_service=service, registry=registry)
    orchestrator = AgentOrchestrator(
        agent_service=service,
        message_bus=PersistentMessageBus(tmp_path / "execution.sqlite3"),
    )
    engine = AgentTeamExecutionEngine(team_engine=teams, orchestrator=orchestrator)
    team = teams.form_team("Build a secure API with tests")
    return engine, team, service


def test_execution_builds_dependency_gated_specialist_workflow(tmp_path):
    engine, team, service = _system(
        tmp_path, [_round("approve", "approve", "approve", "approve")]
    )

    result = asyncio.run(engine.run(team, "Build and verify the API"))

    assert result.workflow.workflow == "dynamic-agent-team"
    by_id = {step.step_id: step for step in result.workflow.steps}
    assert set(by_id) == {"architect", "implementation", "security_review", "qa_review"}
    assert by_id["implementation"].content == "artifact from " + next(
        member.agent.slug for member in team.members
        if member.role is AgentTeamRole.IMPLEMENTER
    )
    assert result.consensus.outcome == "approve"
    assert result.approved is True
    assert result.negotiation_rounds == 0
    assert len(service.calls) == 8


def test_execution_negotiates_disagreement_with_bounded_revote(tmp_path):
    engine, team, _ = _system(
        tmp_path,
        [
            _round("approve", "reject", "approve", "reject"),
            _round("approve", "approve", "approve", "approve"),
        ],
    )

    result = asyncio.run(engine.run(
        team, "Build and verify the API", max_negotiation_rounds=1
    ))

    assert result.consensus.outcome == "approve"
    assert result.approved is True
    assert result.negotiation_rounds == 1


def test_execution_returns_unapproved_when_negotiation_budget_exhausted(tmp_path):
    engine, team, _ = _system(
        tmp_path, [_round("approve", "reject", "approve", "reject")]
    )

    result = asyncio.run(engine.run(
        team, "Build and verify the API", max_negotiation_rounds=0
    ))

    assert result.approved is False
    assert result.consensus.outcome == "no_consensus"
    assert result.negotiation_rounds == 0
