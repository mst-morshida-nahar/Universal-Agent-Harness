import asyncio

from universal_agent_harness.github_adapter import GitHubReadOnlyAdapter
from universal_agent_harness.runtime import ToolArgumentError, ToolCall, ToolRegistry


class SequenceTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        return self.responses.pop(0)


def test_github_adapter_lists_issues_without_pull_request_duplicates():
    transport = SequenceTransport([[
        {
            "number": 12, "title": "Bug report", "state": "open",
            "html_url": "https://github.com/octo/demo/issues/12",
            "pull_request": None, "user": {"login": "reporter"},
        },
        {
            "number": 13, "title": "PR item", "state": "open",
            "html_url": "https://github.com/octo/demo/pull/13",
            "pull_request": {"url": "https://api.github.com/pr/13"},
            "user": {"login": "author"},
        },
    ]])
    tools = ToolRegistry()
    GitHubReadOnlyAdapter("octo/demo", transport=transport).register_tools(tools)

    result = asyncio.run(tools.execute(ToolCall(
        "issue-call", "github_list_issues", {"state": "open", "per_page": 20}
    )))

    assert [item["number"] for item in result] == [12]
    assert transport.calls[0][0].endswith("/issues?state=open&per_page=20")


def test_github_adapter_lists_pull_requests_with_safe_pagination():
    transport = SequenceTransport([[
        {
            "number": 24, "title": "Improve tests", "state": "open",
            "html_url": "https://github.com/octo/demo/pull/24",
            "user": {"login": "reviewer"},
            "head": {"ref": "feature/test"}, "base": {"ref": "main"},
            "draft": False,
        }
    ]])
    tools = ToolRegistry()
    GitHubReadOnlyAdapter("octo/demo", transport=transport).register_tools(tools)

    result = asyncio.run(tools.execute(ToolCall(
        "pr-call", "github_list_pull_requests", {"state": "open", "per_page": 5}
    )))

    assert result[0]["number"] == 24
    assert result[0]["head"] == "feature/test"
    assert result[0]["base"] == "main"
    assert transport.calls[0][0].endswith("/pulls?state=open&per_page=5")


def test_github_list_tools_reject_invalid_pagination_and_state_before_transport():
    transport = SequenceTransport([])
    tools = ToolRegistry()
    GitHubReadOnlyAdapter("octo/demo", transport=transport).register_tools(tools)

    for args in (
        {"state": "merged"},
        {"per_page": 101},
        {"per_page": 0},
    ):
        try:
            asyncio.run(tools.execute(ToolCall(
                "bad-call", "github_list_pull_requests", args
            )))
        except (ValueError, ToolArgumentError):
            pass
        else:
            raise AssertionError("invalid list arguments must be rejected")

    assert transport.calls == []
