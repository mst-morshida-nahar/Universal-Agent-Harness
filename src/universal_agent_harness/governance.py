"""Per-agent permissions, safe delegation, and append-only audit events."""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .agent_fabric import AgentMessage, PersistentMessageBus
from .agent_registry import UniversalAgentRegistry
from .runtime import ToolCall, ToolRegistry


class PermissionDenied(PermissionError):
    """Raised when an agent attempts an action outside its permission profile."""


@dataclass(frozen=True, slots=True)
class PermissionProfile:
    """Explicit allow-lists and a hard delegation-depth ceiling for one agent."""

    allowed_tools: frozenset[str] = field(default_factory=frozenset)
    allowed_agents: frozenset[str] = field(default_factory=frozenset)
    max_delegation_depth: int = 0

    def __post_init__(self) -> None:
        if self.max_delegation_depth < 0:
            raise ValueError("max_delegation_depth cannot be negative")
        if any(not item.strip() for item in self.allowed_tools | self.allowed_agents):
            raise ValueError("permission names cannot be empty")


class AgentPermissionPolicy:
    """Fail-closed lookup of per-agent tool and delegation permissions."""

    def __init__(self, profiles: Mapping[str, PermissionProfile]) -> None:
        self._profiles = dict(profiles)
        if any(not slug.strip() for slug in self._profiles):
            raise ValueError("agent slugs cannot be empty")
        if any(not isinstance(profile, PermissionProfile) for profile in self._profiles.values()):
            raise TypeError("every permission profile must be a PermissionProfile")

    def profile_for(self, agent: str) -> PermissionProfile:
        try:
            return self._profiles[agent]
        except KeyError as exc:
            raise PermissionDenied(f"no permission profile for agent: {agent}") from exc

    def can_use_tool(self, agent: str, tool: str) -> bool:
        return tool in self.profile_for(agent).allowed_tools

    def can_delegate(self, sender: str, recipient: str, *, depth: int) -> bool:
        profile = self.profile_for(sender)
        return (
            depth >= 1
            and depth <= profile.max_delegation_depth
            and recipient in profile.allowed_agents
        )


@dataclass(frozen=True, slots=True)
class AuditEvent:
    event_id: str
    actor: str
    action: str
    decision: str
    correlation_id: str
    created_at: str
    details_json: str


_SECRET_KEY = re.compile(r"(secret|token|password|api[_-]?key|authorization|credential)", re.I)


def _safe_details(value: Any) -> Any:
    """Remove credential-shaped fields before audit persistence."""
    if isinstance(value, Mapping):
        return {
            str(key): ("[REDACTED]" if _SECRET_KEY.search(str(key)) else _safe_details(item))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_safe_details(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class AuditTrail:
    """SQLite audit store with database triggers preventing update/delete."""

    def __init__(self, database: str | Path) -> None:
        self.database = str(database)
        if self.database != ":memory:":
            Path(self.database).expanduser().parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS governance_audit_events (
                    event_id TEXT PRIMARY KEY,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    decision TEXT NOT NULL CHECK(decision IN ('allowed','denied','failed')),
                    correlation_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    details_json TEXT NOT NULL
                )"""
            )
            db.execute(
                """CREATE INDEX IF NOT EXISTS idx_governance_audit_correlation
                   ON governance_audit_events(correlation_id, created_at, event_id)"""
            )
            db.execute(
                """CREATE TRIGGER IF NOT EXISTS governance_audit_no_update
                   BEFORE UPDATE ON governance_audit_events
                   BEGIN SELECT RAISE(ABORT, 'audit events are append-only'); END"""
            )
            db.execute(
                """CREATE TRIGGER IF NOT EXISTS governance_audit_no_delete
                   BEFORE DELETE ON governance_audit_events
                   BEGIN SELECT RAISE(ABORT, 'audit events are append-only'); END"""
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def record(
        self, *, actor: str, action: str, decision: str, correlation_id: str,
        details: Mapping[str, Any] | None = None,
    ) -> AuditEvent:
        if decision not in {"allowed", "denied", "failed"}:
            raise ValueError("unsupported audit decision")
        if not actor.strip() or not action.strip() or not correlation_id.strip():
            raise ValueError("actor, action, and correlation_id are required")
        event = AuditEvent(
            event_id=str(uuid.uuid4()),
            actor=actor,
            action=action,
            decision=decision,
            correlation_id=correlation_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            details_json=json.dumps(
                _safe_details(details or {}), sort_keys=True, separators=(",", ":")
            ),
        )
        with self._connect() as db:
            db.execute(
                """INSERT INTO governance_audit_events
                   (event_id,actor,action,decision,correlation_id,created_at,details_json)
                   VALUES(?,?,?,?,?,?,?)""",
                (event.event_id, event.actor, event.action, event.decision,
                 event.correlation_id, event.created_at, event.details_json),
            )
        return event

    def list_events(self, *, correlation_id: str | None = None, limit: int = 100):
        bounded_limit = max(1, min(int(limit), 1000))
        with self._connect() as db:
            if correlation_id is None:
                rows = db.execute(
                    """SELECT * FROM governance_audit_events
                       ORDER BY created_at,event_id LIMIT ?""", (bounded_limit,)
                ).fetchall()
            else:
                rows = db.execute(
                    """SELECT * FROM governance_audit_events WHERE correlation_id=?
                       ORDER BY created_at,event_id LIMIT ?""",
                    (correlation_id, bounded_limit),
                ).fetchall()
        return tuple(AuditEvent(
            event_id=row["event_id"], actor=row["actor"], action=row["action"],
            decision=row["decision"], correlation_id=row["correlation_id"],
            created_at=row["created_at"], details_json=row["details_json"],
        ) for row in rows)


class GovernedToolExecutor:
    """Applies per-agent tool allow-lists before delegating to the shared registry."""

    def __init__(
        self, tools: ToolRegistry, policy: AgentPermissionPolicy, audit: AuditTrail
    ) -> None:
        self.tools = tools
        self.policy = policy
        self.audit = audit

    async def execute(
        self, agent: str, call: ToolCall, *, correlation_id: str
    ) -> Any:
        action = f"tool:{call.name}"
        try:
            allowed = self.policy.can_use_tool(agent, call.name)
        except PermissionDenied:
            self.audit.record(
                actor=agent, action=action, decision="denied",
                correlation_id=correlation_id, details={"reason": "unknown_agent"},
            )
            raise
        if not allowed:
            self.audit.record(
                actor=agent, action=action, decision="denied",
                correlation_id=correlation_id, details={"reason": "tool_not_allowlisted"},
            )
            raise PermissionDenied(f"agent {agent!r} is not allowed to use tool {call.name!r}")
        try:
            result = await self.tools.execute(call)
        except Exception as exc:
            self.audit.record(
                actor=agent, action=action, decision="failed",
                correlation_id=correlation_id,
                details={"error_type": type(exc).__name__},
            )
            raise
        self.audit.record(
            actor=agent, action=action, decision="allowed",
            correlation_id=correlation_id, details={"tool_call_id": call.id},
        )
        return result


class AgentDelegator:
    """Validates catalog identities and permission depth before durable task handoff."""

    def __init__(
        self, registry: UniversalAgentRegistry, policy: AgentPermissionPolicy,
        message_bus: PersistentMessageBus, audit: AuditTrail,
        agent_service: Any | None = None,
    ) -> None:
        self.registry = registry
        self.policy = policy
        self.message_bus = message_bus
        self.audit = audit
        self.agent_service = agent_service

    def delegate(
        self, *, sender: str, recipient: str, objective: str,
        correlation_id: str, depth: int,
    ) -> AgentMessage:
        if not objective.strip() or not correlation_id.strip():
            raise ValueError("objective and correlation_id are required")
        action = f"delegate:{recipient}"
        try:
            self.registry.get(sender)
            self.registry.get(recipient)
            allowed = self.policy.can_delegate(sender, recipient, depth=depth)
        except (KeyError, PermissionDenied) as exc:
            self.audit.record(
                actor=sender, action=action, decision="denied",
                correlation_id=correlation_id,
                details={"reason": "unknown_or_unprofiled_agent", "depth": depth},
            )
            raise PermissionDenied(str(exc)) from exc
        if not allowed:
            self.audit.record(
                actor=sender, action=action, decision="denied",
                correlation_id=correlation_id,
                details={"reason": "delegation_not_allowlisted_or_depth_exceeded", "depth": depth},
            )
            raise PermissionDenied(
                f"agent {sender!r} cannot delegate to {recipient!r} at depth {depth}"
            )
        message = self.message_bus.send(
            sender=sender,
            recipient=recipient,
            kind="task",
            payload={"objective": objective, "delegation_depth": depth},
            correlation_id=correlation_id,
        )
        self.audit.record(
            actor=sender, action=action, decision="allowed",
            correlation_id=correlation_id,
            details={"message_id": message.message_id, "depth": depth},
        )
        return message

    async def delegate_and_run(
        self, *, sender: str, recipient: str, objective: str,
        correlation_id: str, depth: int, max_steps: int = 8,
    ) -> AgentMessage:
        """Execute an approved handoff and return a correlated result message.

        The target must also exist in the injected AgentService catalog. The
        durable task is claimed before execution and acknowledged after a result
        or failure event has been recorded.
        """
        if self.agent_service is None:
            raise RuntimeError("delegate_and_run requires an AgentService")
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        task = self.delegate(
            sender=sender, recipient=recipient, objective=objective,
            correlation_id=correlation_id, depth=depth,
        )
        worker_id = f"delegation-{task.message_id}"
        claimed = self.message_bus.claim_message(task.message_id, worker_id=worker_id)
        if claimed is None:
            raise RuntimeError("delegated task could not be claimed")
        try:
            result = await self.agent_service.run(
                recipient, objective, max_steps=max_steps
            )
        except Exception as exc:
            self.message_bus.send(
                sender=recipient, recipient=sender, kind="event",
                payload={"status": "failed", "error_type": type(exc).__name__},
                correlation_id=correlation_id,
            )
            self.audit.record(
                actor=sender, action=f"delegate_run:{recipient}", decision="failed",
                correlation_id=correlation_id,
                details={"task_message_id": task.message_id, "error_type": type(exc).__name__},
            )
            self.message_bus.acknowledge(task.message_id, worker_id=worker_id)
            raise
        response = self.message_bus.send(
            sender=recipient, recipient=sender, kind="result",
            payload={"content": result.content, "model_steps": result.steps},
            correlation_id=correlation_id,
        )
        if not self.message_bus.acknowledge(task.message_id, worker_id=worker_id):
            raise RuntimeError("delegated task could not be acknowledged")
        self.audit.record(
            actor=sender, action=f"delegate_run:{recipient}", decision="allowed",
            correlation_id=correlation_id,
            details={
                "task_message_id": task.message_id,
                "result_message_id": response.message_id,
                "model_steps": result.steps,
            },
        )
        return response
