from __future__ import annotations
import json
from pathlib import Path
from universal_agent_harness.agent_fabric import PersistentMessageBus
ROOT = Path(__file__).resolve().parents[1]
def test_agent_catalog_exposes_100_distinct_specialists_with_shared_capabilities():
    path = ROOT / "agents" / "catalog.json"
    assert path.is_file(), "runtime agent catalog must exist"
    agents = json.loads(path.read_text(encoding="utf-8"))["agents"]
    assert len(agents) == 100
    assert len({a["id"] for a in agents}) == 100
    assert len({a["domain"] for a in agents}) == 100
    required = {"expert_coding", "agent_skill_creation", "plugin_creation", "agent_to_agent_communication"}
    assert all(required.issubset(set(a["core_skills"])) for a in agents)
def test_every_agent_has_a_distinct_specialist_skill_bundle():
    agents = json.loads((ROOT / "agents" / "catalog.json").read_text(encoding="utf-8"))["agents"]
    assert len({tuple(a["specialist_skills"]) for a in agents}) == 100
def test_message_history_survives_restarting_the_bus(tmp_path):
    from universal_agent_harness.agent_fabric import PersistentMessageBus
    path = tmp_path / "fabric.sqlite3"
    sent = PersistentMessageBus(path).send(sender="planner", recipient="coder", kind="task", payload={"goal":"implement"})
    received = PersistentMessageBus(path).inbox("coder")
    assert len(received) == 1 and received[0].message_id == sent.message_id
    assert received[0].payload == {"goal":"implement"} and received[0].correlation_id == sent.correlation_id
def test_claims_are_exclusive_and_acknowledgements_require_owner(tmp_path):
    from universal_agent_harness.agent_fabric import PersistentMessageBus
    bus = PersistentMessageBus(tmp_path / "fabric.sqlite3")
    msg = bus.send(sender="planner", recipient="tester", kind="task", payload={"case":"smoke"})
    claim = bus.claim_next("tester", worker_id="worker-1")
    assert claim.message_id == msg.message_id
    assert bus.claim_next("tester", worker_id="worker-2") is None
    assert bus.acknowledge(msg.message_id, worker_id="worker-2") is False
    assert bus.acknowledge(msg.message_id, worker_id="worker-1") is True
    assert bus.history(msg.correlation_id)[0].status == "acknowledged"


def test_message_bus_can_claim_a_specific_message_without_stealing_older_work(tmp_path):
    bus = PersistentMessageBus(tmp_path / "fabric.sqlite3")
    older = bus.send(sender="planner", recipient="coder", kind="task", payload={"n": 1})
    target = bus.send(sender="planner", recipient="coder", kind="task", payload={"n": 2})

    claimed = bus.claim_message(target.message_id, worker_id="orchestrator")

    assert claimed.message_id == target.message_id
    assert bus.inbox("coder")[0].message_id == older.message_id
    assert bus.acknowledge(target.message_id, worker_id="orchestrator")
