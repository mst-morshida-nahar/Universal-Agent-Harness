import asyncio
import sqlite3

import pytest

from universal_agent_harness.runtime import ToolCall, ToolRegistry
from universal_agent_harness.sqlite_adapter import ReadOnlySQLiteAdapter, SQLiteReadOnlyError


def make_database(path):
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE accounts (id INTEGER PRIMARY KEY, label TEXT)")
        db.executemany("INSERT INTO accounts(label) VALUES (?)", [("checking",), ("savings",)])


def test_sqlite_adapter_executes_parameterized_select_and_returns_rows(tmp_path):
    path = tmp_path / "data.sqlite"
    make_database(path)
    tools = ToolRegistry()
    ReadOnlySQLiteAdapter(path).register_tools(tools)

    result = asyncio.run(tools.execute(ToolCall(
        "db-read", "database_read_query",
        {"query": "SELECT id, label FROM accounts WHERE label = :label", "parameters": {"label": "savings"}},
    )))

    assert result["columns"] == ["id", "label"]
    assert result["rows"] == [{"id": 2, "label": "savings"}]
    assert result["truncated"] is False


@pytest.mark.parametrize("query", [
    "INSERT INTO accounts(label) VALUES ('unsafe')",
    "DELETE FROM accounts",
    "DROP TABLE accounts",
    "PRAGMA table_info(accounts)",
    "ATTACH DATABASE ':memory:' AS other",
])
def test_sqlite_adapter_blocks_mutation_and_pragma_operations(tmp_path, query):
    path = tmp_path / "data.sqlite"
    make_database(path)
    tools = ToolRegistry()
    ReadOnlySQLiteAdapter(path).register_tools(tools)

    with pytest.raises((SQLiteReadOnlyError, sqlite3.DatabaseError)):
        asyncio.run(tools.execute(ToolCall(
            "db-write-attempt", "database_read_query", {"query": query}
        )))


def test_sqlite_adapter_enforces_row_limit(tmp_path):
    path = tmp_path / "data.sqlite"
    make_database(path)
    tools = ToolRegistry()
    ReadOnlySQLiteAdapter(path, max_rows=1).register_tools(tools)

    result = asyncio.run(tools.execute(ToolCall(
        "db-limit", "database_read_query", {"query": "SELECT * FROM accounts"}
    )))

    assert len(result["rows"]) == 1
    assert result["truncated"] is True

def test_sqlite_adapter_access_is_governed_and_audited(tmp_path):
    from universal_agent_harness.governance import (
        AgentPermissionPolicy, AuditTrail, GovernedToolExecutor,
        PermissionDenied, PermissionProfile,
    )

    path = tmp_path / "data.sqlite"
    make_database(path)
    tools = ToolRegistry()
    ReadOnlySQLiteAdapter(path).register_tools(tools)
    policy = AgentPermissionPolicy({
        "database-engineer": PermissionProfile(
            allowed_tools=frozenset({"database_read_query"})
        ),
        "youtube-producer": PermissionProfile(),
    })
    audit = AuditTrail(tmp_path / "audit.sqlite")
    governed = GovernedToolExecutor(tools, policy, audit)

    result = asyncio.run(governed.execute(
        "database-engineer",
        ToolCall("db-governed", "database_read_query", {"query": "SELECT count(*) AS total FROM accounts"}),
        correlation_id="db-task-1",
    ))
    assert result["rows"] == [{"total": 2}]
    assert audit.list_events(correlation_id="db-task-1")[0].decision == "allowed"

    with pytest.raises(PermissionDenied):
        asyncio.run(governed.execute(
            "youtube-producer",
            ToolCall("db-denied", "database_read_query", {"query": "SELECT * FROM accounts"}),
            correlation_id="db-task-2",
        ))
    denied = audit.list_events(correlation_id="db-task-2")
    assert len(denied) == 1
    assert denied[0].decision == "denied"
