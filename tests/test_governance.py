from __future__ import annotations

import pytest

from universal_agent_harness.agent_fabric import PersistentMessageBus
from universal_agent_harness.agent_registry import UniversalAgentRegistry
from universal_agent_harness.governance import (
    AgentDelegator,
    AgentPermissionPolicy,
    AuditTrail,
    GovernedToolExecutor,
    PermissionDenied,
    PermissionProfile,
)
from universal_agent_harness.runtime import ToolCall, ToolRegistry


def policy():
    return AgentPermissionPolicy({
        "software-architect": PermissionProfile(
            allowed_tools=frozenset({"search"}),
            allowed_agents=frozenset({"backend-engineer"}),
            max_delegation_depth=2,
        ),
        "backend-engineer": PermissionProfile(
            allowed_tools=frozenset({"read_file"}),
            allowed_agents=frozenset(),
            max_delegation_depth=0,
        ),
    })


def test_agent_tool_allowlist_blocks_unauthorized_handler_and_audits(tmp_path):
    events = AuditTrail(tmp_path / "audit.sqlite3")
    executed = []
    tools = ToolRegistry()
    tools.register("delete_all", lambda: executed.append(True))
    executor = GovernedToolExecutor(tools, policy(), events)

    with pytest.raises(PermissionDenied):
        import asyncio
        asyncio.run(executor.execute("software-architect", ToolCall("t1", "delete_all", {}), correlation_id="c1"))

    assert executed == []
    rows = events.list_events(correlation_id="c1")
    assert len(rows) == 1
    assert rows[0].actor == "software-architect"
    assert rows[0].action == "tool:delete_all"
    assert rows[0].decision == "denied"


def test_allowed_tool_is_executed_and_audited_without_argument_values(tmp_path):
    events = AuditTrail(tmp_path / "audit.sqlite3")
    tools = ToolRegistry()
    tools.register("search", lambda query: {"matches": 1})
    executor = GovernedToolExecutor(tools, policy(), events)

    import asyncio
    result = asyncio.run(executor.execute(
        "software-architect", ToolCall("t2", "search", {"query": "private text"}),
        correlation_id="c2",
    ))

    assert result == {"matches": 1}
    rows = events.list_events(correlation_id="c2")
    assert rows[0].decision == "allowed"
    assert "private text" not in rows[0].details_json


def test_unknown_agent_is_denied(tmp_path):
    events = AuditTrail(tmp_path / "audit.sqlite3")
    executor = GovernedToolExecutor(ToolRegistry(), policy(), events)
    with pytest.raises(PermissionDenied):
        import asyncio
        asyncio.run(executor.execute("ghost", ToolCall("t3", "search", {}), correlation_id="c3"))


def test_delegation_validates_catalog_policy_depth_and_preserves_correlation(tmp_path):
    registry = UniversalAgentRegistry.load()
    bus = PersistentMessageBus(tmp_path / "messages.sqlite3")
    events = AuditTrail(tmp_path / "audit.sqlite3")
    delegator = AgentDelegator(registry, policy(), bus, events)

    task = delegator.delegate(
        sender="software-architect", recipient="backend-engineer", objective="Implement tests",
        correlation_id="workflow-1", depth=1,
    )

    assert task.sender == "software-architect"
    assert task.recipient == "backend-engineer"
    assert task.correlation_id == "workflow-1"
    assert task.kind == "task"
    assert bus.inbox("backend-engineer")[0].message_id == task.message_id
    assert events.list_events(correlation_id="workflow-1")[0].decision == "allowed"


def test_delegation_rejects_unapproved_recipient_and_depth(tmp_path):
    registry = UniversalAgentRegistry.load()
    bus = PersistentMessageBus(tmp_path / "messages.sqlite3")
    events = AuditTrail(tmp_path / "audit.sqlite3")
    delegator = AgentDelegator(registry, policy(), bus, events)

    with pytest.raises(PermissionDenied):
        delegator.delegate(
            sender="software-architect", recipient="security-architect", objective="review",
            correlation_id="workflow-2", depth=1,
        )
    with pytest.raises(PermissionDenied):
        delegator.delegate(
            sender="software-architect", recipient="backend-engineer", objective="too deep",
            correlation_id="workflow-3", depth=3,
        )


def test_audit_trail_is_append_only_and_survives_restart(tmp_path):
    path = tmp_path / "audit.sqlite3"
    trail = AuditTrail(path)
    first = trail.record(
        actor="software-architect", action="delegate:coder", decision="allowed",
        correlation_id="audit-1", details={"depth": 1},
    )
    restarted = AuditTrail(path)
    second = restarted.record(
        actor="software-architect", action="delegate:coder", decision="denied",
        correlation_id="audit-1", details={"depth": 3},
    )

    rows = restarted.list_events(correlation_id="audit-1")
    assert [row.event_id for row in rows] == [first.event_id, second.event_id]
    assert [row.decision for row in rows] == ["allowed", "denied"]
