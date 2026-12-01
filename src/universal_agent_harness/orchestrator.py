"""Deterministic DAG orchestration for specialist agents."""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from .agent_fabric import PersistentMessageBus
from .agents import AgentService


@dataclass(frozen=True, slots=True)
class WorkflowStep:
    id: str
    agent: str
    task: str
    depends_on: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class WorkflowPlan:
    name: str
    steps: tuple[WorkflowStep, ...]


@dataclass(frozen=True, slots=True)
class WorkflowStepResult:
    step_id: str
    agent: str
    content: str


@dataclass(frozen=True, slots=True)
class WorkflowResult:
    workflow: str
    correlation_id: str
    steps: tuple[WorkflowStepResult, ...]

    @property
    def content(self) -> str:
        return "\\n\\n".join(
            f"[{step.step_id} / {step.agent}]\\n{step.content}" for step in self.steps
        )


class AgentOrchestrator:
    """Executes a validated dependency graph and records every handoff."""

    def __init__(
        self,
        *,
        agent_service: AgentService,
        message_bus: PersistentMessageBus,
        worker_id: str = "uah-orchestrator",
    ) -> None:
        if not worker_id.strip():
            raise ValueError("worker_id cannot be empty")
        self.agent_service = agent_service
        self.message_bus = message_bus
        self.worker_id = worker_id

    @staticmethod
    def _execution_order(plan: WorkflowPlan) -> tuple[WorkflowStep, ...]:
        if not plan.name.strip():
            raise ValueError("workflow name cannot be empty")
        if not plan.steps:
            raise ValueError("workflow must contain at least one step")
        by_id: dict[str, WorkflowStep] = {}
        for step in plan.steps:
            if not step.id.strip() or not step.agent.strip() or not step.task.strip():
                raise ValueError("step id, agent, and task are required")
            if step.id in by_id:
                raise ValueError(f"duplicate step id: {step.id}")
            by_id[step.id] = step
        for step in plan.steps:
            for dependency in step.depends_on:
                if dependency not in by_id:
                    raise ValueError(
                        f"unknown dependency {dependency!r} for step {step.id!r}"
                    )
                if dependency == step.id:
                    raise ValueError(f"cycle detected at step {step.id!r}")

        pending = {step.id: set(step.depends_on) for step in plan.steps}
        ordered: list[WorkflowStep] = []
        while pending:
            ready = [
                step.id for step in plan.steps
                if step.id in pending and not pending[step.id]
            ]
            if not ready:
                raise ValueError("cycle detected in workflow dependencies")
            for step_id in ready:
                ordered.append(by_id[step_id])
                del pending[step_id]
                for dependencies in pending.values():
                    dependencies.discard(step_id)
        return tuple(ordered)

    async def run(
        self,
        plan: WorkflowPlan,
        *,
        objective: str,
        max_steps: int = 8,
    ) -> WorkflowResult:
        if not objective.strip():
            raise ValueError("objective cannot be empty")
        order = self._execution_order(plan)
        correlation_id = str(uuid.uuid4())
        completed: dict[str, WorkflowStepResult] = {}
        results: list[WorkflowStepResult] = []

        for step in order:
            upstream = [
                completed[dependency]
                for dependency in step.depends_on
            ]
            context = "\\n\\n".join(
                f"Dependency {item.step_id} ({item.agent}) result:\\n{item.content}"
                for item in upstream
            )
            task = (
                f"Workflow: {plan.name}\\nObjective: {objective}\\n"
                f"Your step: {step.task}\\n"
                f"Acceptance: complete only this specialist step; report evidence, "
                f"assumptions and remaining risks.\\n{context}"
            )
            task_message = self.message_bus.send(
                sender=self.worker_id,
                recipient=step.agent,
                kind="task",
                payload={"workflow": plan.name, "step_id": step.id, "task": task},
                correlation_id=correlation_id,
            )
            claimed = self.message_bus.claim_message(
                task_message.message_id, worker_id=self.worker_id
            )
            if claimed is None:
                raise RuntimeError(f"could not claim workflow task: {step.id}")
            try:
                agent_result = await self.agent_service.run(
                    step.agent, task, max_steps=max_steps
                )
            except Exception as exc:
                self.message_bus.send(
                    sender=step.agent,
                    recipient=self.worker_id,
                    kind="event",
                    payload={
                        "workflow": plan.name,
                        "step_id": step.id,
                        "status": "failed",
                        "error_type": type(exc).__name__,
                    },
                    correlation_id=correlation_id,
                )
                self.message_bus.acknowledge(
                    claimed.message_id, worker_id=self.worker_id
                )
                raise
            step_result = WorkflowStepResult(
                step_id=step.id, agent=step.agent, content=agent_result.content
            )
            self.message_bus.send(
                sender=step.agent,
                recipient=self.worker_id,
                kind="result",
                payload={
                    "workflow": plan.name,
                    "step_id": step.id,
                    "content": agent_result.content,
                    "model_steps": agent_result.steps,
                },
                correlation_id=correlation_id,
            )
            if not self.message_bus.acknowledge(
                claimed.message_id, worker_id=self.worker_id
            ):
                raise RuntimeError(f"could not acknowledge workflow task: {step.id}")
            completed[step.id] = step_result
            results.append(step_result)

        return WorkflowResult(
            workflow=plan.name,
            correlation_id=correlation_id,
            steps=tuple(results),
        )


def secure_software_delivery_workflow() -> WorkflowPlan:
    """Reference workflow spanning architecture, implementation, QA, security and release."""
    return WorkflowPlan(
        name="secure-software-delivery",
        steps=(
            WorkflowStep(
                id="architecture",
                agent="software-architect",
                task="Design the solution, interfaces, constraints, and acceptance criteria.",
            ),
            WorkflowStep(
                id="implementation",
                agent="backend-engineer",
                task="Implement the approved design with focused automated tests.",
                depends_on=("architecture",),
            ),
            WorkflowStep(
                id="quality-gate",
                agent="qa-engineer",
                task="Assess test coverage, edge cases, regressions, and reproducibility.",
                depends_on=("implementation",),
            ),
            WorkflowStep(
                id="security-review",
                agent="security-architect",
                task="Review threat boundaries, data handling, access control, and unsafe behavior.",
                depends_on=("implementation",),
            ),
            WorkflowStep(
                id="release-readiness",
                agent="release-manager",
                task="Evaluate QA and security findings; produce a release readiness decision.",
                depends_on=("quality-gate", "security-review"),
            ),
        ),
    )
