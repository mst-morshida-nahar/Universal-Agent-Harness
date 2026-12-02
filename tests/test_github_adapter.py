from __future__ import annotations

import base64

import pytest

from universal_agent_harness.github_adapter import (
    GitHubReadOnlyAdapter,
    GitHubAPIError,
    InvalidRepository,
    UnsafeRepositoryPath,
)
from universal_agent_harness.runtime import ToolRegistry


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def test_github_adapter_registers_only_read_tools_and_reads_repo_metadata():
    transport = FakeTransport([{
        "full_name": "octo/demo",
        "private": False,
        "default_branch": "main",
        "html_url": "https://github.com/octo/demo",
    }])
    registry = ToolRegistry()
    adapter = GitHubReadOnlyAdapter("octo/demo", transport=transport)
    adapter.register_tools(registry)

    assert registry.names() == ("github_list_issues", "github_list_pull_requests", "github_read_file", "github_repo_metadata")
    import asyncio
    result = asyncio.run(registry.execute(
        __import__("universal_agent_harness.runtime", fromlist=["ToolCall"]).ToolCall(
            "call-1", "github_repo_metadata", {}
        )
    ))
    assert result["full_name"] == "octo/demo"
    assert transport.calls[0][0] == "https://api.github.com/repos/octo/demo"


def test_github_adapter_reads_and_decodes_file_with_optional_token():
    payload = "safe source".encode()
    transport = FakeTransport([{
        "type": "file",
        "encoding": "base64",
        "size": len(payload),
        "content": base64.b64encode(payload).decode(),
        "path": "src/main.py",
        "html_url": "https://github.com/octo/demo/blob/main/src/main.py",
    }])
    registry = ToolRegistry()
    adapter = GitHubReadOnlyAdapter(
        "octo/demo", token_provider=lambda: "test-token", transport=transport
    )
    adapter.register_tools(registry)
    from universal_agent_harness.runtime import ToolCall
    import asyncio
    result = asyncio.run(registry.execute(ToolCall(
        "call-2", "github_read_file", {"path": "src/main.py", "ref": "main"}
    )))

    assert result["content"] == "safe source"
    assert transport.calls[0][0].endswith("/contents/src/main.py?ref=main")
    assert transport.calls[0][1]["Authorization"] == "Bearer test-token"


@pytest.mark.parametrize("repository", ["", "octo", "../demo", "octo/demo/extra"])
def test_github_adapter_rejects_invalid_repository(repository):
    with pytest.raises(InvalidRepository):
        GitHubReadOnlyAdapter(repository)


@pytest.mark.parametrize("path", ["", "/etc/passwd", "../secret", "src/../secret", "a\\x00b"])
def test_github_adapter_rejects_unsafe_paths_before_transport(path):
    transport = FakeTransport([])
    registry = ToolRegistry()
    GitHubReadOnlyAdapter("octo/demo", transport=transport).register_tools(registry)
    from universal_agent_harness.runtime import ToolCall
    import asyncio
    with pytest.raises(UnsafeRepositoryPath):
        asyncio.run(registry.execute(ToolCall(
            "call-3", "github_read_file", {"path": path}
        )))
    assert transport.calls == []


def test_github_adapter_never_exposes_write_operations():
    registry = ToolRegistry()
    GitHubReadOnlyAdapter("octo/demo", transport=FakeTransport([])).register_tools(registry)
    assert not any(word in name for name in registry.names() for word in ("write", "delete", "merge"))
