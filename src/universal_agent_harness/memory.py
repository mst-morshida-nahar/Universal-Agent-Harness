"""Governed, evidence-grounded episodic memory and reusable agent lessons."""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .governance import AgentPermissionPolicy, AuditTrail, PermissionDenied

_SECRET_KEY = re.compile(
    r"(secret|token|password|api[_-]?key|authorization|credential|private[_-]?key)",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(
    r"(?i)(\\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|password|secret)"
    r"\\s*[:=]\\s*)[^\\s,;]+|\\bBearer\\s+[A-Za-z0-9._~+/=-]+"
    r"|\\b(?:ghp_|github_pat_|sk-|xox[baprs]-)[A-Za-z0-9_-]{8,}"
)


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): "[REDACTED]" if _SECRET_KEY.search(str(k)) else _sanitize(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, str):
        return _SECRET_VALUE.sub(r"\\1[REDACTED]", value)
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return str(value)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class EpisodeRecord:
    episode_id: str
    tenant_id: str
    project_id: str
    correlation_id: str
    actor: str
    objective: str
    agent_ids: tuple[str, ...]
    outcome: str
    summary: str
    evidence_json: str
    validated: bool
    created_at: str


@dataclass(frozen=True, slots=True)
class LearningCandidate:
    candidate_id: str
    source_episode_id: str
    tenant_id: str
    project_id: str
    author: str
    title: str
    lesson: str
    domain: str
    status: str
    created_at: str


@dataclass(frozen=True, slots=True)
class ValidatedLesson:
    lesson_id: str
    source_episode_id: str
    tenant_id: str
    project_id: str
    author: str
    title: str
    lesson: str
    domain: str
    reviewers: tuple[str, ...]
    created_at: str


class AgentMemoryLearningEngine:
    """Scoped SQLite memory; only independently reviewed lessons are retrievable."""

    def __init__(
        self, database: str | Path, *, audit_trail: AuditTrail | None = None,
        permission_policy: AgentPermissionPolicy | None = None,
        max_record_chars: int = 8000, max_results: int = 5,
        max_context_chars: int = 12000,
    ) -> None:
        if (permission_policy is None) != (audit_trail is None):
            raise ValueError("permission_policy and audit_trail must be configured together")
        if not isinstance(max_record_chars, int) or isinstance(max_record_chars, bool) or max_record_chars < 128:
            raise ValueError("max_record_chars must be an integer of at least 128")
        if not isinstance(max_results, int) or isinstance(max_results, bool) or not 1 <= max_results <= 20:
            raise ValueError("max_results must be between 1 and 20")
        if not isinstance(max_context_chars, int) or isinstance(max_context_chars, bool) or max_context_chars < 128:
            raise ValueError("max_context_chars must be an integer of at least 128")
        self.database = str(database)
        self.audit_trail = audit_trail
        self.permission_policy = permission_policy
        self.max_record_chars = max_record_chars
        self.max_results = max_results
        self.max_context_chars = max_context_chars
        if self.database != ":memory:":
            Path(self.database).expanduser().parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS agent_memory_episodes (
                    episode_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL,
                    project_id TEXT NOT NULL, correlation_id TEXT NOT NULL,
                    actor TEXT NOT NULL, objective TEXT NOT NULL,
                    agent_ids_json TEXT NOT NULL, outcome TEXT NOT NULL
                        CHECK(outcome IN ('success','failed')),
                    summary TEXT NOT NULL, evidence_json TEXT NOT NULL,
                    validated INTEGER NOT NULL CHECK(validated IN (0,1)),
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memory_episode_scope
                    ON agent_memory_episodes(tenant_id, project_id, created_at);
                CREATE TRIGGER IF NOT EXISTS agent_memory_episodes_no_update
                    BEFORE UPDATE ON agent_memory_episodes
                    BEGIN SELECT RAISE(ABORT, 'memory episodes are append-only'); END;
                CREATE TRIGGER IF NOT EXISTS agent_memory_episodes_no_delete
                    BEFORE DELETE ON agent_memory_episodes
                    BEGIN SELECT RAISE(ABORT, 'memory episodes are append-only'); END;
                CREATE TABLE IF NOT EXISTS agent_memory_candidates (
                    candidate_id TEXT PRIMARY KEY, source_episode_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL, project_id TEXT NOT NULL,
                    author TEXT NOT NULL, title TEXT NOT NULL, lesson TEXT NOT NULL,
                    domain TEXT NOT NULL, status TEXT NOT NULL
                        CHECK(status IN ('pending','approved')),
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agent_memory_reviews (
                    candidate_id TEXT NOT NULL, reviewer TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(candidate_id, reviewer)
                );
                CREATE TABLE IF NOT EXISTS agent_memory_lessons (
                    lesson_id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL UNIQUE,
                    source_episode_id TEXT NOT NULL, tenant_id TEXT NOT NULL,
                    project_id TEXT NOT NULL, author TEXT NOT NULL,
                    title TEXT NOT NULL, lesson TEXT NOT NULL, domain TEXT NOT NULL,
                    reviewers_json TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memory_lessons_scope
                    ON agent_memory_lessons(tenant_id, project_id, domain, created_at);
                CREATE TRIGGER IF NOT EXISTS agent_memory_lessons_no_update
                    BEFORE UPDATE ON agent_memory_lessons
                    BEGIN SELECT RAISE(ABORT, 'validated lessons are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS agent_memory_lessons_no_delete
                    BEFORE DELETE ON agent_memory_lessons
                    BEGIN SELECT RAISE(ABORT, 'validated lessons are immutable'); END;
            """)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def _authorize(self, actor: str, action: str, correlation_id: str) -> None:
        if not isinstance(actor, str) or not actor.strip():
            raise PermissionDenied("a non-empty agent identity is required")
        if self.permission_policy is None:
            if self.audit_trail is not None:
                self.audit_trail.record(
                    actor=actor, action=f"memory:{action}", decision="allowed",
                    correlation_id=correlation_id,
                )
            return
        try:
            allowed = self.permission_policy.can_use_tool(actor, f"memory:{action}")
        except PermissionDenied:
            self.audit_trail.record(
                actor=actor, action=f"memory:{action}", decision="denied",
                correlation_id=correlation_id, details={"reason": "unknown_or_unprofiled_agent"},
            )
            raise
        if not allowed:
            self.audit_trail.record(
                actor=actor, action=f"memory:{action}", decision="denied",
                correlation_id=correlation_id, details={"reason": "not_allowlisted"},
            )
            raise PermissionDenied(f"agent {actor!r} cannot access memory:{action}")
        self.audit_trail.record(
            actor=actor, action=f"memory:{action}", decision="allowed",
            correlation_id=correlation_id,
        )

    @staticmethod
    def _required(value: str, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} cannot be empty")
        return value.strip()

    def record_episode(
        self, *, actor: str, tenant_id: str, project_id: str,
        correlation_id: str, objective: str, agent_ids: tuple[str, ...],
        outcome: str, summary: str, evidence: tuple[Mapping[str, Any], ...] = (),
        validated: bool = False,
    ) -> EpisodeRecord:
        tenant_id = self._required(tenant_id, "tenant_id")
        project_id = self._required(project_id, "project_id")
        correlation_id = self._required(correlation_id, "correlation_id")
        objective = _sanitize(self._required(objective, "objective"))
        summary = _sanitize(self._required(summary, "summary"))
        if outcome not in {"success", "failed"}:
            raise ValueError("outcome must be success or failed")
        if not isinstance(validated, bool) or (validated and outcome != "success"):
            raise ValueError("only successful episodes may be marked validated")
        if not isinstance(agent_ids, (tuple, list)) or not agent_ids or any(
            not isinstance(item, str) or not item.strip() for item in agent_ids
        ):
            raise ValueError("agent_ids must contain non-empty agent identities")
        if not isinstance(evidence, (tuple, list)) or any(not isinstance(item, Mapping) for item in evidence):
            raise ValueError("evidence must be a sequence of mappings")
        safe_evidence = json.dumps(_sanitize(evidence), sort_keys=True, separators=(",", ":"))
        total = len(objective) + len(summary) + len(safe_evidence) + sum(map(len, agent_ids))
        if total > self.max_record_chars:
            raise ValueError(f"episode exceeds max_record_chars ({self.max_record_chars})")
        self._authorize(actor, "write", correlation_id)
        record = EpisodeRecord(
            episode_id=str(uuid.uuid4()), tenant_id=tenant_id, project_id=project_id,
            correlation_id=correlation_id, actor=actor, objective=objective,
            agent_ids=tuple(agent_ids), outcome=outcome, summary=summary,
            evidence_json=safe_evidence, validated=validated, created_at=_now(),
        )
        with self._connect() as db:
            db.execute(
                "INSERT INTO agent_memory_episodes VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (record.episode_id, record.tenant_id, record.project_id, record.correlation_id,
                 record.actor, record.objective, json.dumps(record.agent_ids), record.outcome,
                 record.summary, record.evidence_json, int(record.validated), record.created_at),
            )
        return record

    def propose_lesson(
        self, *, actor: str, episode_id: str, tenant_id: str, project_id: str,
        title: str, lesson: str, domain: str,
    ) -> LearningCandidate:
        tenant_id = self._required(tenant_id, "tenant_id")
        project_id = self._required(project_id, "project_id")
        title = _sanitize(self._required(title, "title"))
        lesson = _sanitize(self._required(lesson, "lesson"))
        domain = _sanitize(self._required(domain, "domain"))
        if len(title) + len(lesson) + len(domain) > self.max_record_chars:
            raise ValueError(f"candidate exceeds max_record_chars ({self.max_record_chars})")
        self._authorize(actor, "write", episode_id)
        with self._connect() as db:
            episode = db.execute(
                """SELECT * FROM agent_memory_episodes
                   WHERE episode_id=? AND tenant_id=? AND project_id=?""",
                (episode_id, tenant_id, project_id),
            ).fetchone()
            if episode is None:
                raise PermissionDenied("source episode is outside the requested memory scope")
            if episode["outcome"] != "success" or not episode["validated"]:
                raise ValueError("lesson requires a validated successful episode")
            candidate = LearningCandidate(
                candidate_id=str(uuid.uuid4()), source_episode_id=episode_id,
                tenant_id=tenant_id, project_id=project_id, author=actor,
                title=title, lesson=lesson, domain=domain, status="pending", created_at=_now(),
            )
            db.execute(
                "INSERT INTO agent_memory_candidates VALUES(?,?,?,?,?,?,?,?,?,?)",
                (candidate.candidate_id, candidate.source_episode_id, candidate.tenant_id,
                 candidate.project_id, candidate.author, candidate.title, candidate.lesson,
                 candidate.domain, candidate.status, candidate.created_at),
            )
        return candidate

    def approve_lesson(
        self, *, reviewer: str, candidate_id: str, tenant_id: str, project_id: str,
    ) -> ValidatedLesson | None:
        reviewer = self._required(reviewer, "reviewer")
        tenant_id = self._required(tenant_id, "tenant_id")
        project_id = self._required(project_id, "project_id")
        self._authorize(reviewer, "promote", candidate_id)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            candidate = db.execute(
                """SELECT * FROM agent_memory_candidates
                   WHERE candidate_id=? AND tenant_id=? AND project_id=?""",
                (candidate_id, tenant_id, project_id),
            ).fetchone()
            if candidate is None:
                raise PermissionDenied("candidate is outside the requested memory scope")
            if candidate["status"] != "pending":
                raise ValueError("candidate has already been promoted")
            if reviewer == candidate["author"]:
                raise PermissionDenied("an independent reviewer cannot approve their own lesson")
            existing = db.execute(
                "SELECT reviewer FROM agent_memory_reviews WHERE candidate_id=? ORDER BY created_at, reviewer",
                (candidate_id,),
            ).fetchall()
            reviewers = [row["reviewer"] for row in existing]
            if reviewer in reviewers:
                raise PermissionDenied("reviewers must be distinct")
            db.execute("INSERT INTO agent_memory_reviews VALUES(?,?,?)",
                       (candidate_id, reviewer, _now()))
            reviewers.append(reviewer)
            if len(reviewers) < 2:
                return None
            validated = ValidatedLesson(
                lesson_id=str(uuid.uuid4()), source_episode_id=candidate["source_episode_id"],
                tenant_id=tenant_id, project_id=project_id, author=candidate["author"],
                title=candidate["title"], lesson=candidate["lesson"], domain=candidate["domain"],
                reviewers=tuple(reviewers), created_at=_now(),
            )
            db.execute(
                "INSERT INTO agent_memory_lessons VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (validated.lesson_id, candidate_id, validated.source_episode_id,
                 validated.tenant_id, validated.project_id, validated.author, validated.title,
                 validated.lesson, validated.domain, json.dumps(validated.reviewers),
                 validated.created_at),
            )
            db.execute("UPDATE agent_memory_candidates SET status='approved' WHERE candidate_id=?",
                       (candidate_id,))
            return validated

    def search_lessons(
        self, query: str, *, actor: str, tenant_id: str, project_id: str,
        limit: int | None = None, domain: str | None = None,
    ) -> tuple[ValidatedLesson, ...]:
        query = self._required(query, "query")
        tenant_id = self._required(tenant_id, "tenant_id")
        project_id = self._required(project_id, "project_id")
        selected_limit = self.max_results if limit is None else limit
        if not isinstance(selected_limit, int) or isinstance(selected_limit, bool) or selected_limit < 1:
            raise ValueError("limit must be a positive integer")
        selected_limit = min(selected_limit, self.max_results, 20)
        self._authorize(actor, "read", f"memory-search:{tenant_id}:{project_id}")
        with self._connect() as db:
            if domain is None:
                rows = db.execute(
                    """SELECT * FROM agent_memory_lessons WHERE tenant_id=? AND project_id=?
                       ORDER BY created_at DESC, lesson_id""", (tenant_id, project_id),
                ).fetchall()
            else:
                rows = db.execute(
                    """SELECT * FROM agent_memory_lessons
                       WHERE tenant_id=? AND project_id=? AND domain=?
                       ORDER BY created_at DESC, lesson_id""", (tenant_id, project_id, domain),
                ).fetchall()
        terms = set(re.findall(r"[a-z0-9]+", query.casefold()))
        ranked = []
        for row in rows:
            haystack = f"{row['title']} {row['lesson']} {row['domain']}".casefold()
            overlap = len(terms & set(re.findall(r"[a-z0-9]+", haystack)))
            if overlap:
                ranked.append((overlap, row["lesson_id"], row))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        results: list[ValidatedLesson] = []
        used_chars = 0
        for _, _, row in ranked:
            if len(results) >= selected_limit:
                break
            item_chars = len(row["title"]) + len(row["lesson"]) + len(row["domain"])
            if used_chars + item_chars > self.max_context_chars:
                continue
            results.append(ValidatedLesson(
                lesson_id=row["lesson_id"], source_episode_id=row["source_episode_id"],
                tenant_id=row["tenant_id"], project_id=row["project_id"], author=row["author"],
                title=row["title"], lesson=row["lesson"], domain=row["domain"],
                reviewers=tuple(json.loads(row["reviewers_json"])), created_at=row["created_at"],
            ))
            used_chars += item_chars
        return tuple(results)
