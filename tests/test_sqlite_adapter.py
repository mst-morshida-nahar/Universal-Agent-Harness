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
