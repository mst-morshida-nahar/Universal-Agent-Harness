from __future__ import annotations

import sqlite3

import pytest

from universal_agent_harness import (
    AgentMemoryLearningEngine,
    AgentPermissionPolicy,
    AuditTrail,
    PermissionDenied,
    PermissionProfile,
)


def _engine(tmp_path, *, policy=None):
    audit = AuditTrail(tmp_path / "memory-audit.sqlite3")
    engine = AgentMemoryLearningEngine(
        tmp_path / "agent-memory.sqlite3",
        audit_trail=audit,
        permission_policy=policy,
    )
    return engine, audit


def _episode(engine, *, tenant="tenant-a", project="project-a", outcome="success", validated=True):
    return engine.record_episode(
        actor="backend-engineer",
        tenant_id=tenant,
        project_id=project,
        correlation_id="workflow-001",
        objective="Harden the API authentication flow",
        agent_ids=("backend-engineer", "security-architect"),
        outcome=outcome,
        summary="Implemented token rotation and verified expiry handling.",
        validated=validated,
    )


def test_only_successfully_validated_episode_can_be_promoted(tmp_path):
    engine, _ = _engine(tmp_path)
    good = _episode(engine)
    failed = _episode(engine, outcome="failed", validated=False)
    unvalidated = _episode(engine, validated=False)

    good_candidate = engine.propose_lesson(
        actor="backend-engineer", episode_id=good.episode_id,
        tenant_id="tenant-a", project_id="project-a",
        title="Rotate API tokens", lesson="Rotate tokens and enforce expiry checks.",
        domain="application-security",
    )
    assert good_candidate.status == "pending"

    for episode in (failed, unvalidated):
        with pytest.raises(ValueError, match="validated successful episode"):
            engine.propose_lesson(
                actor="backend-engineer", episode_id=episode.episode_id,
                tenant_id="tenant-a", project_id="project-a",
                title="Unsafe lesson", lesson="Do not reuse this.",
                domain="application-security",
            )


def test_two_independent_reviewers_are_required_before_lesson_retrieval(tmp_path):
    engine, _ = _engine(tmp_path)
    episode = _episode(engine)
    candidate = engine.propose_lesson(
        actor="backend-engineer", episode_id=episode.episode_id,
        tenant_id="tenant-a", project_id="project-a",
        title="Token rotation", lesson="Rotate refresh tokens after use.",
        domain="application-security",
    )

    assert engine.search_lessons(
        "refresh tokens", actor="backend-engineer",
        tenant_id="tenant-a", project_id="project-a",
    ) == ()
    assert engine.approve_lesson(
        reviewer="security-architect", candidate_id=candidate.candidate_id,
        tenant_id="tenant-a", project_id="project-a",
    ) is None
    lesson = engine.approve_lesson(
        reviewer="qa-engineer", candidate_id=candidate.candidate_id,
        tenant_id="tenant-a", project_id="project-a",
    )
    assert lesson is not None
    assert lesson.reviewers == ("security-architect", "qa-engineer")
    assert engine.search_lessons(
        "refresh tokens", actor="backend-engineer",
        tenant_id="tenant-a", project_id="project-a",
    ) == (lesson,)


def test_author_cannot_approve_own_lesson_and_reviewers_must_be_distinct(tmp_path):
    engine, _ = _engine(tmp_path)
    episode = _episode(engine)
    candidate = engine.propose_lesson(
        actor="backend-engineer", episode_id=episode.episode_id,
        tenant_id="tenant-a", project_id="project-a",
        title="Token rotation", lesson="Rotate refresh tokens after use.",
        domain="application-security",
    )
    with pytest.raises(PermissionDenied, match="independent reviewer"):
        engine.approve_lesson(
            reviewer="backend-engineer", candidate_id=candidate.candidate_id,
            tenant_id="tenant-a", project_id="project-a",
        )
    engine.approve_lesson(
        reviewer="security-architect", candidate_id=candidate.candidate_id,
        tenant_id="tenant-a", project_id="project-a",
    )
    with pytest.raises(PermissionDenied, match="distinct"):
        engine.approve_lesson(
            reviewer="security-architect", candidate_id=candidate.candidate_id,
            tenant_id="tenant-a", project_id="project-a",
        )


def test_memory_is_isolated_by_tenant_and_project(tmp_path):
    engine, _ = _engine(tmp_path)
    episode = _episode(engine)
    candidate = engine.propose_lesson(
        actor="backend-engineer", episode_id=episode.episode_id,
        tenant_id="tenant-a", project_id="project-a",
        title="Token rotation", lesson="Rotate refresh tokens after use.",
        domain="application-security",
    )
    engine.approve_lesson(
        reviewer="security-architect", candidate_id=candidate.candidate_id,
        tenant_id="tenant-a", project_id="project-a",
    )
    lesson = engine.approve_lesson(
        reviewer="qa-engineer", candidate_id=candidate.candidate_id,
        tenant_id="tenant-a", project_id="project-a",
    )
    assert lesson is not None
    assert engine.search_lessons(
        "refresh tokens", actor="backend-engineer",
        tenant_id="tenant-b", project_id="project-a",
    ) == ()
    assert engine.search_lessons(
        "refresh tokens", actor="backend-engineer",
        tenant_id="tenant-a", project_id="project-b",
    ) == ()


def test_memory_governance_denies_ungranted_access_and_audits_it(tmp_path):
    policy = AgentPermissionPolicy({
        "backend-engineer": PermissionProfile(allowed_tools=frozenset(), max_delegation_depth=0)
    })
    engine, audit = _engine(tmp_path, policy=policy)
    with pytest.raises(PermissionDenied):
        _episode(engine)
    assert any(event.decision == "denied" for event in audit.list_events())


def test_memory_persists_across_restart_and_redacts_secrets(tmp_path):
    engine, _ = _engine(tmp_path)
    episode = engine.record_episode(
        actor="backend-engineer", tenant_id="tenant-a", project_id="project-a",
        correlation_id="workflow-002", objective="Secure service",
        agent_ids=("backend-engineer",), outcome="success",
        summary="API token rotation completed; api_key=should-never-persist",
        evidence=({"api_key": "should-never-persist", "check": "expiry"},),
        validated=True,
    )
    candidate = engine.propose_lesson(
        actor="backend-engineer", episode_id=episode.episode_id,
        tenant_id="tenant-a", project_id="project-a",
        title="Token expiry", lesson="Always verify token expiry.",
        domain="security",
    )
    engine.approve_lesson(
        reviewer="security-architect", candidate_id=candidate.candidate_id,
        tenant_id="tenant-a", project_id="project-a",
    )
    engine.approve_lesson(
        reviewer="qa-engineer", candidate_id=candidate.candidate_id,
        tenant_id="tenant-a", project_id="project-a",
    )

    restarted = AgentMemoryLearningEngine(tmp_path / "agent-memory.sqlite3")
    found = restarted.search_lessons(
        "token expiry", actor="backend-engineer",
        tenant_id="tenant-a", project_id="project-a",
    )
    assert len(found) == 1
    assert found[0].source_episode_id == episode.episode_id
    assert "should-never-persist" not in str(found)
    with sqlite3.connect(tmp_path / "agent-memory.sqlite3") as db:
        stored = db.execute(
            "SELECT summary, evidence_json FROM agent_memory_episodes WHERE episode_id=?",
            (episode.episode_id,),
        ).fetchone()
    assert "should-never-persist" not in stored[0]
    assert "should-never-persist" not in stored[1]
    assert "[REDACTED]" in stored[0]
    assert "[REDACTED]" in stored[1]


def test_memory_bounds_record_size(tmp_path):
    audit = AuditTrail(tmp_path / "bounded-audit.sqlite3")
    engine = AgentMemoryLearningEngine(
        tmp_path / "bounded-memory.sqlite3", audit_trail=audit, max_record_chars=128
    )
    with pytest.raises(ValueError, match="max_record_chars"):
        engine.record_episode(
            actor="backend-engineer", tenant_id="tenant-a", project_id="project-a",
            correlation_id="workflow-003", objective="x" * 500,
            agent_ids=("backend-engineer",), outcome="success",
            summary="small", validated=True,
        )

\n\ndef test_memory_search_respects_configured_result_limit(tmp_path):
    audit = AuditTrail(tmp_path / "limited-audit.sqlite3")
    engine = AgentMemoryLearningEngine(
        tmp_path / "limited-memory.sqlite3", audit_trail=audit, max_results=1
    )
    for index in range(2):
        episode = engine.record_episode(
            actor="backend-engineer", tenant_id="tenant-a", project_id="project-a",
            correlation_id=f"workflow-limit-{index}", objective="Improve token security",
            agent_ids=("backend-engineer",), outcome="success",
            summary="Validated token rotation.", validated=True,
        )
        candidate = engine.propose_lesson(
            actor="backend-engineer", episode_id=episode.episode_id,
            tenant_id="tenant-a", project_id="project-a",
            title=f"Token security {index}", lesson=f"Rotate tokens safely {index}.",
            domain="security",
        )
        engine.approve_lesson(
            reviewer="security-architect", candidate_id=candidate.candidate_id,
            tenant_id="tenant-a", project_id="project-a",
        )
        engine.approve_lesson(
            reviewer="qa-engineer", candidate_id=candidate.candidate_id,
            tenant_id="tenant-a", project_id="project-a",
        )
    assert len(engine.search_lessons(
        "token security rotate", actor="backend-engineer",
        tenant_id="tenant-a", project_id="project-a", limit=10,
    )) == 1
