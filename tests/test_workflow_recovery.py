from __future__ import annotations

import asyncio

import pytest

from universal_agent_harness.agent_fabric import PersistentMessageBus
from universal_agent_harness.orchestrator import AgentOrchestrator, WorkflowPlan, WorkflowStep
from universal_agent_harness.runtime import AgentResult, Message


class RecoveryService:
    def __init__(self, failures=None, *, delay=0):
        self.failures = dict(failures or {})
        self.delay = delay
        self.calls = []

    async def run(self, name, task, *, max_steps=8):
        self.calls.append(name)
        if self.delay:
            await asyncio.sleep(self.delay)
        remaining = self.failures.get(name, 0)
        if remaining:
            self.failures[name] = remaining - 1
            raise ConnectionError(f"temporary failure from {name}")
        return AgentResult(
            content=f"{name} completed",
            messages=(Message(role="assistant", content=f"{name} completed"),),
            steps=1,
        )


def sample_plan():
    return WorkflowPlan(
        name="recoverable",
        steps=(
            WorkflowStep(id="design", agent="architect", task="Design"),
            WorkflowStep(id="build", agent="coder", task="Build", depends_on=("design",)),
        ),
    )


def test_retry_retries_transient_agent_failure_and_persists_success(tmp_path):
    service = RecoveryService({"architect": 1})
    bus = PersistentMessageBus(tmp_path / "recovery.sqlite3")
    orchestrator = AgentOrchestrator(agent_service=service, message_bus=bus)

    result = asyncio.run(orchestrator.run(
        sample_plan(), objective="Build safely", max_retries=1,
        retry_delay=0, step_timeout=2,
    ))

    assert service.calls == ["architect", "architect", "coder"]
    assert [item.step_id for item in result.steps] == ["design", "build"]
    state = bus.load_workflow(result.correlation_id)
    assert state["steps"]["design"]["status"] == "completed"
    assert state["steps"]["build"]["status"] == "completed"


def test_resume_skips_completed_steps_after_process_restart(tmp_path):
    path = tmp_path / "recovery.sqlite3"
    first_service = RecoveryService({"coder": 1})
    first_bus = PersistentMessageBus(path)
    first = AgentOrchestrator(agent_service=first_service, message_bus=first_bus)
    with pytest.raises(ConnectionError):
        asyncio.run(first.run(
            sample_plan(), objective="Build safely", max_retries=0,
            retry_delay=0, step_timeout=2, correlation_id="workflow-123",
        ))

    restarted_service = RecoveryService()
    restarted = AgentOrchestrator(
        agent_service=restarted_service,
        message_bus=PersistentMessageBus(path),
    )
    result = asyncio.run(restarted.run(
        sample_plan(), objective="Build safely", resume=True,
        correlation_id="workflow-123", max_retries=0, retry_delay=0,
        step_timeout=2,
    ))

    assert restarted_service.calls == ["coder"]
    assert [item.step_id for item in result.steps] == ["design", "build"]
    assert result.correlation_id == "workflow-123"


def test_timeout_is_bounded_and_recorded_as_failed(tmp_path):
    service = RecoveryService(delay=0.05)
    bus = PersistentMessageBus(tmp_path / "timeout.sqlite3")
    orchestrator = AgentOrchestrator(agent_service=service, message_bus=bus)

    with pytest.raises(TimeoutError):
        asyncio.run(orchestrator.run(
            WorkflowPlan("slow", (WorkflowStep("slow", "slow-agent", "Wait"),)),
            objective="Timeout test", max_retries=0, retry_delay=0,
            step_timeout=0.001, correlation_id="timeout-123",
        ))

    state = bus.load_workflow("timeout-123")
    assert state["steps"]["slow"]["status"] == "failed"


def test_resume_rejects_unknown_or_mismatched_checkpoint(tmp_path):
    bus = PersistentMessageBus(tmp_path / "recovery.sqlite3")
    orchestrator = AgentOrchestrator(agent_service=RecoveryService(), message_bus=bus)

    with pytest.raises(ValueError, match="checkpoint"):
        asyncio.run(orchestrator.run(
            sample_plan(), objective="Build safely", resume=True,
            correlation_id="missing-checkpoint",
        ))
