"""Read-only GitHub REST adapter with repository and path confinement.

The adapter is bound to one repository. It exposes GET-only tools, accepts
credentials only from an injected provider (GITHUB_TOKEN by default), and
never returns or logs credential material.
"""
from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from .runtime import ToolRegistry


class InvalidRepository(ValueError):
    """The configured repository is not an owner/name pair."""


class UnsafeRepositoryPath(ValueError):
    """A requested repository path escapes the repository root."""


class GitHubAPIError(RuntimeError):
    """A sanitized GitHub API failure that never includes response secrets."""

    def __init__(self, status: int | None, message: str = "GitHub API request failed"):
        self.status = status
        super().__init__(f"{message} (HTTP {status})" if status else message)


class CredentialProvider(Protocol):
    def __call__(self) -> str | None:
        """Return a GitHub token, or None for public unauthenticated reads."""


Transport = Callable[[str, Mapping[str, str]], Any]


def _environment_token() -> str | None:
    value = os.environ.get("GITHUB_TOKEN")
    return value if value else None


def _http_get(url: str, headers: Mapping[str, str]) -> Any:
    request = urllib.request.Request(url, headers=dict(headers), method="GET")
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            payload = response.read(1_100_000)
    except urllib.error.HTTPError as exc:
        raise GitHubAPIError(exc.code) from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise GitHubAPIError(None, "GitHub network request failed") from None
    if len(payload) > 1_000_000:
        raise GitHubAPIError(None, "GitHub response exceeded the 1 MB limit")
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise GitHubAPIError(None, "GitHub returned invalid JSON") from None
    if not isinstance(value, (Mapping, list)):
        raise GitHubAPIError(None, "GitHub returned an unexpected response")
    return value


class GitHubReadOnlyAdapter:
    """Expose metadata and text-file reads for exactly one configured repository."""

    name = "github-readonly"
    _REPOSITORY = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")

    def __init__(
        self,
        repository: str,
        *,
        token_provider: CredentialProvider = _environment_token,
        transport: Transport = _http_get,
    ) -> None:
        if not isinstance(repository, str) or not self._REPOSITORY.fullmatch(repository):
            raise InvalidRepository("repository must be an owner/name pair")
        owner, name = repository.split("/", 1)
        if owner in {".", ".."} or name in {".", ".."}:
            raise InvalidRepository("repository must be an owner/name pair")
        self.repository = repository
        self._owner = urllib.parse.quote(owner, safe="")
        self._repo = urllib.parse.quote(name, safe="")
        self._token_provider = token_provider
        self._transport = transport

    def _get(self, endpoint: str) -> Any:
        url = f"https://api.github.com/repos/{self._owner}/{self._repo}"
        if endpoint:
            url = f"{url}/{endpoint}"
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "universal-agent-harness",
        }
        token = self._token_provider()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            return self._transport(url, headers)
        except GitHubAPIError:
            raise
        except Exception:
            # Adapter boundaries must not leak transport exceptions or headers.
            raise GitHubAPIError(None) from None

    def _repo_metadata(self) -> dict[str, Any]:
        data = self._get("")
        if not isinstance(data, Mapping):
            raise GitHubAPIError(None, "GitHub repository metadata response is invalid")
        fields = ("full_name", "private", "default_branch", "html_url", "description")
        return {key: data[key] for key in fields if key in data}

    @staticmethod
    def _validate_path(path: str) -> str:
        if (
            not isinstance(path, str)
            or not path
            or path.startswith("/")
            or "\x00" in path
            or "\\" in path
            or any(part in {"", ".", ".."} for part in path.split("/"))
        ):
            raise UnsafeRepositoryPath("path must be a safe repository-relative file path")
        return path

    def _read_file(self, path: str, ref: str = "HEAD") -> dict[str, Any]:
        safe_path = self._validate_path(path)
        if not isinstance(ref, str) or not ref or "\x00" in ref:
            raise ValueError("ref must be a non-empty Git reference")
        encoded_path = urllib.parse.quote(safe_path, safe="/")
        encoded_ref = urllib.parse.quote(ref, safe="")
        data = self._get(f"contents/{encoded_path}?ref={encoded_ref}")
        if not isinstance(data, Mapping):
            raise GitHubAPIError(None, "GitHub file response is invalid")
        if data.get("type") != "file" or data.get("encoding") != "base64":
            raise GitHubAPIError(None, "GitHub response is not a base64 text file")
        encoded = data.get("content")
        if not isinstance(encoded, str):
            raise GitHubAPIError(None, "GitHub file content is missing")
        try:
            raw = base64.b64decode(encoded, validate=False)
            content = raw.decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            raise GitHubAPIError(None, "GitHub file is not valid UTF-8 base64 content") from None
        if len(raw) > 1_000_000:
            raise GitHubAPIError(None, "GitHub file exceeded the 1 MB limit")
        return {
            "repository": self.repository,
            "path": data.get("path", safe_path),
            "html_url": data.get("html_url"),
            "content": content,
        }

    @staticmethod
    def _validate_list_options(state: str, per_page: int) -> tuple[str, int]:
        if state not in {"open", "closed", "all"}:
            raise ValueError("state must be one of: open, closed, all")
        if not isinstance(per_page, int) or isinstance(per_page, bool) or not 1 <= per_page <= 100:
            raise ValueError("per_page must be an integer from 1 to 100")
        return state, per_page

    @staticmethod
    def _summary(item: Mapping[str, Any]) -> dict[str, Any]:
        user = item.get("user")
        return {
            "number": item.get("number"),
            "title": item.get("title"),
            "state": item.get("state"),
            "html_url": item.get("html_url"),
            "author": user.get("login") if isinstance(user, Mapping) else None,
            "created_at": item.get("created_at"),
            "updated_at": item.get("updated_at"),
        }

    def _list_issues(self, state: str = "open", per_page: int = 30) -> list[dict[str, Any]]:
        state, per_page = self._validate_list_options(state, per_page)
        query = urllib.parse.urlencode({"state": state, "per_page": per_page})
        data = self._get(f"issues?{query}")
        if not isinstance(data, list):
            raise GitHubAPIError(None, "GitHub issues response is invalid")
        return [
            self._summary(item) for item in data
            if isinstance(item, Mapping) and not item.get("pull_request")
        ]

    def _list_pull_requests(self, state: str = "open", per_page: int = 30) -> list[dict[str, Any]]:
        state, per_page = self._validate_list_options(state, per_page)
        query = urllib.parse.urlencode({"state": state, "per_page": per_page})
        data = self._get(f"pulls?{query}")
        if not isinstance(data, list):
            raise GitHubAPIError(None, "GitHub pull requests response is invalid")
        results = []
        for item in data:
            if not isinstance(item, Mapping):
                continue
            summary = self._summary(item)
            head, base = item.get("head"), item.get("base")
            summary.update({
                "head": head.get("ref") if isinstance(head, Mapping) else None,
                "base": base.get("ref") if isinstance(base, Mapping) else None,
                "draft": item.get("draft", False),
                "merged_at": item.get("merged_at"),
            })
            results.append(summary)
        return results

    def register_tools(self, registry: ToolRegistry) -> None:
        registry.register(
            "github_repo_metadata",
            self._repo_metadata,
            description="Read basic metadata for the adapter's configured GitHub repository",
            parameters={"type": "object", "properties": {}, "required": [],
                        "additionalProperties": False},
        )
        registry.register(
            "github_read_file",
            self._read_file,
            description="Read a UTF-8 text file from the adapter's configured GitHub repository",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "ref": {"type": "string"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        )
        for name, handler, description in (
            ("github_list_issues", self._list_issues, "List issues without pull-request duplicates"),
            ("github_list_pull_requests", self._list_pull_requests, "List pull requests for the configured repository"),
        ):
            registry.register(
                name, handler, description=description,
                parameters={
                    "type": "object",
                    "properties": {
                        "state": {"type": "string", "enum": ["open", "closed", "all"]},
                        "per_page": {"type": "integer", "minimum": 1, "maximum": 100},
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            )
