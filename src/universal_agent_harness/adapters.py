"""Explicit adapter registry for external tools and connector integrations.

Adapters are opt-in Python objects. This module does not discover, authenticate to,
or claim a live connection with third-party services.
"""
from __future__ import annotations

from typing import Protocol

from .runtime import ToolRegistry


class ToolAdapter(Protocol):
    """Contract implemented by a connector or plugin adapter."""

    @property
    def name(self) -> str:
        """Stable, unique adapter identifier."""

    def register_tools(self, registry: ToolRegistry) -> None:
        """Register narrowly scoped tools in the supplied shared registry."""


class AdapterAlreadyRegistered(ValueError):
    """Raised when an adapter identifier is reused."""


class AdapterNotFound(LookupError):
    """Raised when a caller mounts an unknown adapter."""


class PluginAdapterRegistry:
    """Explicit allow-list of adapters; mounting is a separate deliberate action."""

    def __init__(self, tools: ToolRegistry) -> None:
        self.tools = tools
        self._adapters: dict[str, ToolAdapter] = {}
        self._mounted: set[str] = set()

    def register(self, adapter: ToolAdapter) -> None:
        name = getattr(adapter, "name", None)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("adapter name must be a non-empty string")
        if name in self._adapters:
            raise AdapterAlreadyRegistered(f"adapter already registered: {name}")
        if not callable(getattr(adapter, "register_tools", None)):
            raise TypeError("adapter must implement register_tools(registry)")
        self._adapters[name] = adapter

    def mount(self, name: str) -> tuple[str, ...]:
        try:
            adapter = self._adapters[name]
        except KeyError as exc:
            raise AdapterNotFound(f"adapter is not registered: {name}") from exc
        if name in self._mounted:
            raise AdapterAlreadyRegistered(f"adapter is already mounted: {name}")
        before = set(self.tools.names())
        adapter.register_tools(self.tools)
        added = tuple(sorted(set(self.tools.names()) - before))
        if not added:
            raise ValueError(f"adapter {name!r} did not register any tools")
        self._mounted.add(name)
        return added

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._adapters))

    def mounted(self) -> tuple[str, ...]:
        return tuple(sorted(self._mounted))
