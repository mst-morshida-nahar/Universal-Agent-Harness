"""Load a complete, fail-closed permission map for the specialist catalog."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .agent_registry import UniversalAgentRegistry
from .governance import AgentPermissionPolicy, PermissionProfile


def load_agent_permission_policy(
    *,
    catalog_path: str | Path | None = None,
    permissions_path: str | Path | None = None,
    known_tools: Iterable[str] = ("github_repo_metadata", "github_read_file", "github_list_issues", "github_list_pull_requests", "database_read_query"),
) -> AgentPermissionPolicy:
    """Load one explicit permission record per catalog agent.

    Unknown/missing agents and unknown tools are rejected. No permissions are
    inferred from an agent's name or skills.
    """
    catalog = UniversalAgentRegistry.load(catalog_path)
    if permissions_path is None:
        root = Path(__file__).resolve().parents[2]
        permissions_path = root / "config" / "agent-permissions.json"
    raw = json.loads(Path(permissions_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("version") != 1:
        raise ValueError("unsupported agent permission map version")
    entries = raw.get("agents")
    if not isinstance(entries, dict):
        raise ValueError("permission map agents must be an object")

    catalog_slugs = {agent.slug for agent in catalog.all()}
    configured_slugs = set(entries)
    missing = sorted(catalog_slugs - configured_slugs)
    unknown = sorted(configured_slugs - catalog_slugs)
    if missing or unknown:
        raise ValueError(
            f"permission map/catalog mismatch; missing={missing}, unknown={unknown}"
        )

    allowed_tool_names = set(known_tools)
    profiles: dict[str, PermissionProfile] = {}
    for slug, entry in entries.items():
        if not isinstance(entry, dict):
            raise ValueError(f"permission profile must be an object: {slug}")
        tools = entry.get("allowed_tools", [])
        agents = entry.get("allowed_agents", [])
        depth = entry.get("max_delegation_depth", 0)
        if (
            not isinstance(tools, list)
            or not all(isinstance(item, str) for item in tools)
            or not isinstance(agents, list)
            or not all(isinstance(item, str) for item in agents)
            or not isinstance(depth, int)
            or isinstance(depth, bool)
        ):
            raise ValueError(f"invalid permission profile fields: {slug}")
        unknown_tools = sorted(set(tools) - allowed_tool_names)
        if unknown_tools:
            raise ValueError(f"unknown tools in profile {slug}: {unknown_tools}")
        profiles[slug] = PermissionProfile(
            allowed_tools=frozenset(tools),
            allowed_agents=frozenset(agents),
            max_delegation_depth=depth,
        )
    return AgentPermissionPolicy(profiles)
