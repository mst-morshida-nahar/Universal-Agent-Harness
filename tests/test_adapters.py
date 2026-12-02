from __future__ import annotations

import pytest

from universal_agent_harness.adapters import (
    AdapterAlreadyRegistered, AdapterNotFound, PluginAdapterRegistry,
)
from universal_agent_harness.runtime import ToolRegistry


class ReadOnlyRepoAdapter:
    name = "github-readonly"

    def register_tools(self, registry):
        registry.register("github_read_file", lambda path: {"path": path})


def test_adapter_is_registered_then_explicitly_mounted():
    tools = ToolRegistry()
    adapters = PluginAdapterRegistry(tools)
    adapters.register(ReadOnlyRepoAdapter())

    assert adapters.names() == ("github-readonly",)
    assert tools.names() == ()
    assert adapters.mount("github-readonly") == ("github_read_file",)
    assert adapters.mounted() == ("github-readonly",)
    assert tools.names() == ("github_read_file",)


def test_adapter_mount_is_idempotency_protected_and_unknown_adapter_fails():
    adapters = PluginAdapterRegistry(ToolRegistry())
    adapters.register(ReadOnlyRepoAdapter())

    with pytest.raises(AdapterNotFound):
        adapters.mount("not-connected")
    adapters.mount("github-readonly")
    with pytest.raises(AdapterAlreadyRegistered):
        adapters.mount("github-readonly")


def test_adapter_registration_rejects_duplicate_ids_and_partial_mounts():
    adapters = PluginAdapterRegistry(ToolRegistry())
    adapters.register(ReadOnlyRepoAdapter())
    with pytest.raises(AdapterAlreadyRegistered):
        adapters.register(ReadOnlyRepoAdapter())

    class BrokenAdapter:
        name = "broken"

        def register_tools(self, registry):
            registry.register("partial_tool", lambda: "no")
            raise RuntimeError("adapter setup failed")

    tools = ToolRegistry()
    registry = PluginAdapterRegistry(tools)
    registry.register(BrokenAdapter())
    with pytest.raises(RuntimeError, match="setup failed"):
        registry.mount("broken")
    assert tools.names() == ()
    assert registry.mounted() == ()
