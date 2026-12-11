"""Behavioral contract for the distributed runtime-host bridge."""

import universal_agent_harness as harness


def test_public_api_exposes_runtime_host_identity_and_fabric_client():
    assert hasattr(harness, "HostIdentity"), (
        "the harness must expose a local Ed25519 runtime-host identity"
    )
    assert hasattr(harness, "FabricHostClient"), (
        "the harness must expose a client for the existing Fabric API"
    )
    assert hasattr(harness, "HostEnrollment"), (
        "the harness must expose the verified host enrollment record"
    )
