"""Tests for the signed distributed runtime-host bridge."""

from __future__ import annotations

import asyncio
import base64
import json
from datetime import datetime, timezone

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

import universal_agent_harness as harness
from universal_agent_harness.runtime_host import canonical_json


class FakeResponse:
    def __init__(self, value):
        self.value = json.dumps(value).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.value


def make_enrollment(identity):
    payload = {
        "protocol": "uar-host-enrollment-v1",
        "purpose": "host_enrollment",
        "workspace_id": "458a3d49-8bf8-4644-a7e4-38b9a30b1359",
        "host_id": "8a6baf0b-29cc-4b10-97c7-26d94a9dcd55",
        "trust_anchor_id": "7a6baf0b-29cc-4b10-97c7-26d94a9dcd55",
        "challenge_id": "6a6baf0b-29cc-4b10-97c7-26d94a9dcd55",
        "challenge": base64.b64encode(b"x" * 32).decode("ascii"),
        "key_id": identity.key_id,
        "host_runtime_id": "personal-node-01",
        "issued_at": "2026-12-11T04:00:00.000Z",
    }
    return {
        "host_id": payload["host_id"],
        "trust_anchor_id": payload["trust_anchor_id"],
        "challenge_id": payload["challenge_id"],
        "challenge": payload["challenge"],
        "host_runtime_id": payload["host_runtime_id"],
        "status": "pending_verification",
        "fingerprint_sha256": identity.fingerprint_sha256,
        "expires_at": "2026-12-11T04:05:00.000Z",
        "signing_payload": payload,
        "signing_payload_canonical_json": canonical_json(payload),
    }


def test_public_api_exposes_runtime_host_identity_and_fabric_client():
    assert harness.HostIdentity
    assert harness.FabricHostClient
    assert harness.HostEnrollment
    assert harness.FabricTaskWorker


def test_host_identity_signs_canonical_json_and_loads_without_overwriting(tmp_path):
    identity_path = tmp_path / "host.key"
    identity = harness.HostIdentity.load_or_create(identity_path, key_id="host-key-01")
    payload = {"z": 2, "a": {"y": True, "x": "hello"}}
    signature = base64.b64decode(identity.sign_json(payload))
    public_key = Ed25519PublicKey.from_public_bytes(
        base64.b64decode(identity.public_key_base64)
    )
    public_key.verify(signature, canonical_json(payload).encode("utf-8"))

    loaded = harness.HostIdentity.load_or_create(identity_path, key_id="host-key-01")
    assert loaded.fingerprint_sha256 == identity.fingerprint_sha256
    assert "private" not in repr(identity).lower()


def test_enrollment_and_verification_use_server_canonical_payload_and_user_jwt():
    identity = harness.HostIdentity.generate(key_id="host-key-01")
    enrollment_payload = make_enrollment(identity)
    requests = []
    responses = iter([{"enrollment": enrollment_payload}, {"verified": True}])

    def opener(request, timeout):
        requests.append(request)
        return FakeResponse(next(responses))

    client = harness.FabricHostClient(
        project_url="https://example.supabase.co",
        publishable_key="sb_publishable_test",
        workspace_id=enrollment_payload["signing_payload"]["workspace_id"],
        access_token="test-user-jwt",
        opener=opener,
    )
    enrollment = client.enroll(
        identity, host_runtime_id="personal-node-01", display_name="Personal Node"
    )
    result = client.verify_enrollment(identity, enrollment)

    assert result["verified"] is True
    assert requests[0].full_url.endswith("/runtime/hosts/enroll")
    assert requests[0].get_header("Authorization") == "Bearer test-user-jwt"
    verify_body = json.loads(requests[1].data)
    assert verify_body["challenge_id"] == enrollment.challenge_id
    signature = base64.b64decode(verify_body["signature"])
    public_key = Ed25519PublicKey.from_public_bytes(
        base64.b64decode(identity.public_key_base64)
    )
    public_key.verify(
        signature, enrollment.signing_payload_canonical_json.encode("utf-8")
    )


def test_heartbeat_is_signed_and_does_not_send_user_bearer_token():
    identity = harness.HostIdentity.generate(key_id="host-key-01")
    value = make_enrollment(identity)
    enrollment = harness.HostEnrollment.from_response(
        value, display_name="Personal Node"
    )
    requests = []

    def opener(request, timeout):
        requests.append(request)
        return FakeResponse({"accepted": True, "connection_status": "connected"})

    client = harness.FabricHostClient(
        project_url="https://example.supabase.co",
        publishable_key="sb_publishable_test",
        workspace_id=value["signing_payload"]["workspace_id"],
        access_token="must-not-be-sent",
        opener=opener,
    )
    response = client.heartbeat(identity, enrollment)

    assert response["accepted"] is True
    request = requests[0]
    assert request.full_url.endswith(f"/runtime/hosts/{enrollment.host_id}/heartbeat")
    assert request.get_header("Apikey") == "sb_publishable_test"
    assert request.get_header("Authorization") is None
    body = json.loads(request.data)
    sent_at = datetime.fromisoformat(body["sent_at"].replace("Z", "+00:00"))
    assert sent_at.tzinfo is not None
    signed_payload = {
        "protocol": "uar-host-heartbeat-v1",
        "purpose": "host_heartbeat",
        "workspace_id": client.workspace_id,
        "host_id": enrollment.host_id,
        "trust_anchor_id": enrollment.trust_anchor_id,
        "key_id": identity.key_id,
        "host_runtime_id": enrollment.host_runtime_id,
        "nonce": body["nonce"],
        "sent_at": body["sent_at"],
        "runtime_version": enrollment.runtime_version,
        "gateway_version": enrollment.gateway_version,
        "protocol_version": enrollment.protocol_version,
    }
    public_key = Ed25519PublicKey.from_public_bytes(
        base64.b64decode(identity.public_key_base64)
    )
    public_key.verify(
        base64.b64decode(body["signature"]),
        canonical_json(signed_payload).encode("utf-8"),
    )


def test_task_worker_renews_lease_and_completes_successful_task():
    class FakeClient:
        def __init__(self):
            self.renewals = 0
            self.completions = []

        def claim_task(self, *, agent_id, lease_seconds):
            return harness.TaskLease("task-1", "lease-1", "later", {"objective": "work"})

        def heartbeat_task(self, lease, *, agent_id, lease_seconds):
            self.renewals += 1
            return True

        def complete_task(self, lease, *, agent_id, succeeded, output_payload=None, error_message=None):
            self.completions.append((succeeded, dict(output_payload or {}), error_message))
            return True

    client = FakeClient()

    async def executor(lease):
        await asyncio.sleep(0.04)
        return {"answer": lease.input_payload["objective"]}

    worker = harness.FabricTaskWorker(
        client, agent_id="agent-1", executor=executor,
        lease_seconds=60, heartbeat_interval=0.01,
    )
    assert asyncio.run(worker.run_once()) is True
    assert client.renewals >= 1
    assert client.completions == [(True, {"answer": "work"}, None)]


def test_task_worker_stops_if_lease_renewal_is_rejected():
    class FakeClient:
        def claim_task(self, *, agent_id, lease_seconds):
            return harness.TaskLease("task-1", "lease-1", "later", {})

        def heartbeat_task(self, lease, *, agent_id, lease_seconds):
            return False

        def complete_task(self, *args, **kwargs):
            raise AssertionError("a worker that lost its lease must not complete the task")

    async def executor(lease):
        await asyncio.sleep(10)
        return {"unsafe": "must not be recorded"}

    worker = harness.FabricTaskWorker(
        FakeClient(), agent_id="agent-1", executor=executor,
        lease_seconds=60, heartbeat_interval=0.01,
    )
    with pytest.raises(harness.TaskLeaseLost):
        asyncio.run(worker.run_once())


def test_task_api_claim_heartbeat_and_completion_use_user_jwt():
    responses = iter([
        {"claim": {
            "claimed_task_id": "task-uuid",
            "lease_token": "lease-uuid",
            "lease_expires_at": "2026-12-11T05:00:00Z",
            "input_payload": {"objective": "execute"},
        }},
        {"renewed": True},
        {"completed": True},
    ])
    requests = []

    def opener(request, timeout):
        requests.append(request)
        return FakeResponse(next(responses))

    client = harness.FabricHostClient(
        project_url="https://example.supabase.co",
        publishable_key="sb_publishable_test",
        workspace_id="workspace-uuid",
        access_token="user-jwt",
        opener=opener,
    )
    lease = client.claim_task(agent_id="agent-uuid", lease_seconds=120)
    assert lease is not None
    assert lease.task_id == "task-uuid"
    assert lease.input_payload == {"objective": "execute"}
    assert client.heartbeat_task(lease, agent_id="agent-uuid", lease_seconds=120) is True
    assert client.complete_task(
        lease, agent_id="agent-uuid", succeeded=True,
        output_payload={"result": "done"},
    ) is True

    assert requests[0].full_url.endswith("/v1/workspaces/workspace-uuid/claim")
    assert requests[1].full_url.endswith("/v1/tasks/task-uuid/heartbeat")
    assert requests[2].full_url.endswith("/v1/tasks/task-uuid/complete")
    assert all(request.get_header("Authorization") == "Bearer user-jwt" for request in requests)
    assert json.loads(requests[0].data) == {"agent_id": "agent-uuid", "lease_seconds": 120}
    assert json.loads(requests[2].data)["output_payload"] == {"result": "done"}


def test_heartbeat_refuses_a_key_that_does_not_match_the_enrollment():
    enrolled_identity = harness.HostIdentity.generate(key_id="host-key-01")
    other_identity = harness.HostIdentity.generate(key_id="host-key-01")
    enrollment = harness.HostEnrollment.from_response(make_enrollment(enrolled_identity))
    calls = []

    def opener(request, timeout):
        calls.append(request)
        return FakeResponse({"accepted": True})

    client = harness.FabricHostClient(
        project_url="https://example.supabase.co",
        publishable_key="sb_publishable_test",
        workspace_id="458a3d49-8bf8-4644-a7e4-38b9a30b1359",
        opener=opener,
    )
    with pytest.raises(ValueError, match="does not match"):
        client.heartbeat(other_identity, enrollment)
    assert calls == []
