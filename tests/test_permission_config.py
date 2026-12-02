from __future__ import annotations

import json

import pytest

from universal_agent_harness.permission_config import load_agent_permission_policy


def test_permission_map_covers_all_100_agents_with_least_privilege_defaults():
    policy = load_agent_permission_policy()
    assert policy.profile_for("software-architect").allowed_tools == frozenset({
        "github_repo_metadata", "github_read_file",
        "github_list_issues", "github_list_pull_requests",
    })
    assert policy.profile_for("youtube-producer").allowed_tools == frozenset()
    assert policy.profile_for("youtube-producer").allowed_agents == frozenset()
    assert policy.profile_for("youtube-producer").max_delegation_depth == 0
    assert policy.profile_for("security-architect").allowed_tools == frozenset({
        "github_repo_metadata", "github_read_file",
        "github_list_issues", "github_list_pull_requests",
    })
    assert policy.profile_for("database-engineer").allowed_tools == frozenset({"github_repo_metadata", "github_read_file", "database_read_query"})


def test_permission_map_rejects_missing_catalog_agents(tmp_path):
    path = tmp_path / "permissions.json"
    path.write_text(json.dumps({"version": 1, "agents": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="permission map/catalog mismatch"):
        load_agent_permission_policy(permissions_path=path)


def test_permission_map_rejects_unknown_tool_grants(tmp_path):
    from pathlib import Path
    import universal_agent_harness.agent_registry as agent_registry

    root = Path(agent_registry.__file__).resolve().parents[2]
    catalog = json.loads((root / "agents" / "catalog.json").read_text(encoding="utf-8"))
    agents = {
        item["slug"]: {
            "allowed_tools": ["github_admin_write"] if item["slug"] == "security-architect" else [],
            "allowed_agents": [],
            "max_delegation_depth": 0,
        }
        for item in catalog["agents"]
    }
    path = tmp_path / "permissions.json"
    path.write_text(json.dumps({"version": 1, "agents": agents}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown tools"):
        load_agent_permission_policy(permissions_path=path)
