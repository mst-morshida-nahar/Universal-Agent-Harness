from __future__ import annotations

import asyncio

import pytest

from universal_agent_harness.agent_fabric import PersistentMessageBus
from universal_agent_harness.orchestrator import (
    AgentOrchestrator,
    WorkflowPlan,
    WorkflowStep,
)


class RecordingAgentService:
    def __init__(self):
        self.calls = []

    async def run(self, name, task, *, max_steps=8):
        from universal_agent_harness.runtime import AgentResult, Message

        self.calls.append((name, task))
        return AgentResult(content=f"{name} completed", messages=(Message(role="assistant", content=f"{name} completed"),), steps=1)


def test_orchestrator_runs_dependencies_and_records_correlated_handoffs(tmp_path):
    service = RecordingAgentService()
    bus = PersistentMessageBus(tmp_path / "fabric.sqlite3")
    orchestrator = AgentOrchestrator(agent_service=service, message_bus=bus)
    plan = WorkflowPlan(
        name="build-and-review",
        steps=(
            WorkflowStep(id="design", agent="planner", task="Plan the change"),
            WorkflowStep(id="implement", agent="coder", task="Implement it", depends_on=("design",)),
            WorkflowStep(id="verify", agent="reviewer", task="Review it", depends_on=("implement",)),
        ),
    )

    result = asyncio.run(orchestrator.run(plan, objective="Build a secure API"))

    assert [step.step_id for step in result.steps] == ["design", "implement", "verify"]
    assert [call[0] for call in service.calls] == ["planner", "coder", "reviewer"]
    assert "planner completed" in service.calls[1][1]
    assert "coder completed" in service.calls[2][1]
    history = bus.history(result.correlation_id)
    assert [message.kind for message in history] == ["task", "result"] * 3
    assert all(message.correlation_id == result.correlation_id for message in history)


def test_orchestrator_rejects_cycles_before_running_agents(tmp_path):
    service = RecordingAgentService()
    orchestrator = AgentOrchestrator(
        agent_service=service,
        message_bus=PersistentMessageBus(tmp_path / "fabric.sqlite3"),
    )
    plan = WorkflowPlan(
        name="cyclic",
        steps=(
            WorkflowStep(id="a", agent="planner", task="A", depends_on=("b",)),
            WorkflowStep(id="b", agent="coder", task="B", depends_on=("a",)),
        ),
    )

    with pytest.raises(ValueError, match="cycle"):
        asyncio.run(orchestrator.run(plan, objective="Never execute this"))

    assert service.calls == []


def test_orchestrator_rejects_unknown_dependency(tmp_path):
    orchestrator = AgentOrchestrator(
        agent_service=RecordingAgentService(),
        message_bus=PersistentMessageBus(tmp_path / "fabric.sqlite3"),
    )
    plan = WorkflowPlan(
        name="invalid",
        steps=(WorkflowStep(id="a", agent="planner", task="A", depends_on=("missing",)),),
    )

    with pytest.raises(ValueError, match="unknown dependency"):
        asyncio.run(orchestrator.run(plan, objective="Validate the plan"))


def test_secure_software_delivery_template_uses_distinct_specialists():
    from universal_agent_harness.orchestrator import secure_software_delivery_workflow

    plan = secure_software_delivery_workflow()

    assert plan.name == "secure-software-delivery"
    assert [step.agent for step in plan.steps] == [
        "software-architect",
        "backend-engineer",
        "qa-engineer",
        "security-architect",
        "release-manager",
    ]
    assert plan.steps[-1].depends_on == ("quality-gate", "security-review")


def test_orchestrator_runs_independent_steps_in_parallel_and_joins_results(tmp_path):
    class ParallelRecordingService(RecordingAgentService):
        def __init__(self):
            super().__init__()
            self.active = 0
            self.max_active = 0
            self.both_started = asyncio.Event()

        async def run(self, name, task, *, max_steps=8):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.calls.append((name, task))
            if name in {"qa", "security"}:
                if self.active == 2:
                    self.both_started.set()
                await asyncio.wait_for(self.both_started.wait(), timeout=1)
                await asyncio.sleep(0)
            from universal_agent_harness.runtime import AgentResult, Message
            self.active -= 1
            return AgentResult(content=f"{name} completed", messages=(Message(role="assistant", content=f"{name} completed"),), steps=1)

    service = ParallelRecordingService()
    bus = PersistentMessageBus(tmp_path / "parallel.sqlite3")
    orchestrator = AgentOrchestrator(agent_service=service, message_bus=bus)
    plan = WorkflowPlan(
        name="parallel-review",
        steps=(
            WorkflowStep(id="implement", agent="coder", task="Implement"),
            WorkflowStep(id="qa", agent="qa", task="Test", depends_on=("implement",)),
            WorkflowStep(id="security", agent="security", task="Review security", depends_on=("implement",)),
            WorkflowStep(id="release", agent="release", task="Release decision", depends_on=("qa", "security")),
        ),
    )

    result = asyncio.run(orchestrator.run(plan, objective="Ship safely", max_concurrency=2))

    assert service.max_active == 2
    assert [item.step_id for item in result.steps] == ["implement", "qa", "security", "release"]
    release_task = next(task for name, task in service.calls if name == "release")
    assert "qa completed" in release_task
    assert "security completed" in release_task


def test_orchestrator_enforces_concurrency_limit(tmp_path):
    class LimitedService(RecordingAgentService):
        def __init__(self):
            super().__init__()
            self.active = 0
            self.max_active = 0

        async def run(self, name, task, *, max_steps=8):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            await asyncio.sleep(0)
            from universal_agent_harness.runtime import AgentResult, Message
            self.active -= 1
            return AgentResult(content=name, messages=(Message(role="assistant", content=name),), steps=1)

    service = LimitedService()
    orchestrator = AgentOrchestrator(
        agent_service=service,
        message_bus=PersistentMessageBus(tmp_path / "limit.sqlite3"),
    )
    plan = WorkflowPlan(
        name="bounded",
        steps=tuple(WorkflowStep(id=f"s{i}", agent=f"a{i}", task="work") for i in range(5)),
    )

    asyncio.run(orchestrator.run(plan, objective="Bound parallelism", max_concurrency=2))

    assert service.max_active <= 2


def test_dynamic_planner_builds_validated_plan_from_structured_agent_output(tmp_path):
    from universal_agent_harness.orchestrator import DynamicWorkflowPlanner
    from universal_agent_harness.runtime import AgentResult, Message

    class PlannerService:
        class Catalog:
            def names(self):
                return ("coder", "planner", "reviewer")

        catalog = Catalog()

        async def run(self, name, task, *, max_steps=8):
            payload = {
                "name": "generated-delivery",
                "steps": [
                    {"id": "design", "agent": "planner", "task": "Design the change", "depends_on": []},
                    {"id": "build", "agent": "coder", "task": "Implement the design", "depends_on": ["design"]},
                    {"id": "review", "agent": "reviewer", "task": "Review implementation", "depends_on": ["build"]},
                ],
            }
            import json
            content = json.dumps(payload)
            return AgentResult(content=content, messages=(Message(role="assistant", content=content),), steps=1)

    planner = DynamicWorkflowPlanner(agent_service=PlannerService())
    plan = asyncio.run(planner.create_plan("Build a secure service", max_plan_steps=4))

    assert plan.name == "generated-delivery"
    assert [step.id for step in plan.steps] == ["design", "build", "review"]
    assert plan.steps[-1].depends_on == ("build",)


def test_dynamic_planner_rejects_unregistered_agent_before_execution():
    from universal_agent_harness.orchestrator import DynamicWorkflowPlanner
    from universal_agent_harness.runtime import AgentResult, Message
    import json

    class PlannerService:
        class Catalog:
            def names(self):
                return ("planner", "coder")

        catalog = Catalog()

        async def run(self, name, task, *, max_steps=8):
            content = json.dumps({"name": "unsafe", "steps": [
                {"id": "x", "agent": "shell-admin", "task": "Run arbitrary shell", "depends_on": []}
            ]})
            return AgentResult(content=content, messages=(Message(role="assistant", content=content),), steps=1)

    planner = DynamicWorkflowPlanner(agent_service=PlannerService())
    with pytest.raises(ValueError, match="unregistered agent"):
        asyncio.run(planner.create_plan("Do work"))


def test_dynamic_planner_rejects_cycles_and_step_limit():
    from universal_agent_harness.orchestrator import DynamicWorkflowPlanner
    from universal_agent_harness.runtime import AgentResult, Message
    import json

    class PlannerService:
        class Catalog:
            def names(self):
                return ("planner", "coder")

        catalog = Catalog()

        async def run(self, name, task, *, max_steps=8):
            content = json.dumps({"name": "cyclic", "steps": [
                {"id": "a", "agent": "planner", "task": "A", "depends_on": ["b"]},
                {"id": "b", "agent": "coder", "task": "B", "depends_on": ["a"]}
            ]})
            return AgentResult(content=content, messages=(Message(role="assistant", content=content),), steps=1)

    planner = DynamicWorkflowPlanner(agent_service=PlannerService())
    with pytest.raises(ValueError, match="cycle"):
        asyncio.run(planner.create_plan("Do work"))
    with pytest.raises(ValueError, match="step limit"):
        asyncio.run(planner.create_plan("Do work", max_plan_steps=1))


def test_dynamic_planner_falls_back_to_registered_software_architect():
    from universal_agent_harness.orchestrator import DynamicWorkflowPlanner
    from universal_agent_harness.runtime import AgentResult, Message
    import json

    class ArchitectOnlyService:
        class Catalog:
            def names(self):
                return ("software-architect", "backend-engineer")

        catalog = Catalog()

        def __init__(self):
            self.called_agent = None

        async def run(self, name, task, *, max_steps=8):
            self.called_agent = name
            content = json.dumps({"name": "one-step", "steps": [
                {"id": "design", "agent": "software-architect", "task": "Design", "depends_on": []}
            ]})
            return AgentResult(content=content, messages=(Message(role="assistant", content=content),), steps=1)

    service = ArchitectOnlyService()
    plan = asyncio.run(DynamicWorkflowPlanner(agent_service=service).create_plan("Design a system"))

    assert service.called_agent == "software-architect"
    assert plan.steps[0].agent == "software-architect"
