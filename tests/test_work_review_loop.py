from __future__ import annotations

import asyncio
import json

import pytest

from universal_agent_harness.governance import AuditTrail
from universal_agent_harness.orchestrator import AgentWorkReviewLoop
from universal_agent_harness.runtime import AgentResult, Message


class ReviewService:
    class Catalog:
        def names(self):
            return ("implementer", "reviewer")

    catalog = Catalog()

    def __init__(self, reviews):
        self.reviews = list(reviews)
        self.calls = []

    async def run(self, name, task, *, max_steps=8):
        self.calls.append((name, task))
        if name == "implementer":
            content = f"implementation-{sum(n == 'implementer' for n, _ in self.calls)}"
        else:
            content = json.dumps(self.reviews.pop(0))
        return AgentResult(
            content=content,
            messages=(Message(role="assistant", content=content),),
            steps=1,
        )


def test_work_review_loop_revises_until_independent_reviewer_approves(tmp_path):
    service = ReviewService([
        {"approved": False, "findings": ["Missing edge-case handling"],
         "revision_instructions": ["Handle empty input and add a regression test"]},
        {"approved": True, "findings": [], "revision_instructions": []},
    ])
    audit = AuditTrail(tmp_path / "review.sqlite3")
    loop = AgentWorkReviewLoop(
        agent_service=service, worker_agent="implementer",
        reviewer_agent="reviewer", audit_trail=audit,
    )

    result = asyncio.run(loop.run("Implement robust parsing", max_iterations=3))

    assert result.approved is True
    assert result.content == "implementation-2"
    assert result.iterations == 2
    assert result.findings == ()
    assert [name for name, _ in service.calls] == [
        "implementer", "reviewer", "implementer", "reviewer"
    ]
    assert "Handle empty input" in service.calls[2][1]
    events = audit.list_events(correlation_id=result.correlation_id)
    assert sum(event.action == "work_review" and event.decision == "denied" for event in events) == 1
    assert sum(event.action == "work_review" and event.decision == "allowed" for event in events) == 1


def test_work_review_loop_returns_unapproved_after_iteration_budget(tmp_path):
    service = ReviewService([
        {"approved": False, "findings": ["Needs tests"],
         "revision_instructions": ["Add tests"]},
        {"approved": False, "findings": ["Still missing tests"],
         "revision_instructions": ["Add integration tests"]},
    ])
    loop = AgentWorkReviewLoop(
        agent_service=service, worker_agent="implementer", reviewer_agent="reviewer"
    )

    result = asyncio.run(loop.run("Implement a feature", max_iterations=2))

    assert result.approved is False
    assert result.iterations == 2
    assert result.findings == ("Still missing tests",)
    assert len(service.calls) == 4


def test_work_review_loop_rejects_malformed_reviewer_output_fail_closed():
    service = ReviewService([{"approved": "yes", "findings": [], "revision_instructions": []}])
    loop = AgentWorkReviewLoop(
        agent_service=service, worker_agent="implementer", reviewer_agent="reviewer"
    )

    with pytest.raises(ValueError, match="reviewer response"):
        asyncio.run(loop.run("Implement a feature"))


def test_work_review_loop_validates_bounds_and_distinct_agents():
    service = ReviewService([])
    with pytest.raises(ValueError, match="distinct"):
        AgentWorkReviewLoop(
            agent_service=service, worker_agent="reviewer", reviewer_agent="reviewer"
        )
    loop = AgentWorkReviewLoop(
        agent_service=service, worker_agent="implementer", reviewer_agent="reviewer"
    )
    with pytest.raises(ValueError, match="max_iterations"):
        asyncio.run(loop.run("Implement", max_iterations=0))


def test_work_review_loop_audits_malformed_review_as_failed(tmp_path):
    service = ReviewService([{"approved": True, "findings": []}])
    audit = AuditTrail(tmp_path / "review.sqlite3")
    loop = AgentWorkReviewLoop(
        agent_service=service, worker_agent="implementer",
        reviewer_agent="reviewer", audit_trail=audit,
    )

    with pytest.raises(ValueError):
        asyncio.run(loop.run("Implement", correlation_id="review-invalid"))

    events = audit.list_events(correlation_id="review-invalid")
    assert events[-1].action == "work_review"
    assert events[-1].decision == "failed"
