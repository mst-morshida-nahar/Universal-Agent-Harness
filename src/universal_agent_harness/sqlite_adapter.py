"""Read-only SQLite adapter with database-level authorizer enforcement."""
from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .runtime import ToolRegistry


class SQLiteReadOnlyError(ValueError):
    """Raised when a request violates the read-only database contract."""


class ReadOnlySQLiteAdapter:
    """Expose parameterized SELECT queries against one configured SQLite file."""

    name = "sqlite-readonly"
    _ALLOWED_ACTIONS = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
    }
    if hasattr(sqlite3, "SQLITE_RECURSIVE"):
        _ALLOWED_ACTIONS.add(sqlite3.SQLITE_RECURSIVE)
    _BLOCKED_FUNCTIONS = {"load_extension", "readfile", "writefile"}

    def __init__(self, database: str | Path, *, max_rows: int = 500) -> None:
        path = Path(database).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError("database must be an existing SQLite file")
        if not isinstance(max_rows, int) or isinstance(max_rows, bool) or not 1 <= max_rows <= 10_000:
            raise ValueError("max_rows must be an integer from 1 to 10000")
        self.database = path
        self.max_rows = max_rows
        self._uri = f"file:{quote(path.as_posix(), safe='/')}?mode=ro"

    @classmethod
    def _authorize(cls, action: int, arg1: str | None, arg2: str | None,
                   database: str | None, source: str | None) -> int:
        if action not in cls._ALLOWED_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            function_name = (arg2 or arg1 or "").lower()
            if function_name in cls._BLOCKED_FUNCTIONS:
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def _query(self, query: str, parameters: Any = None) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise SQLiteReadOnlyError("query must be a non-empty SQL statement")
        if parameters is None:
            parameters = ()
        if not isinstance(parameters, (list, tuple, dict)):
            raise SQLiteReadOnlyError("parameters must be a list, tuple, or mapping")

        connection = sqlite3.connect(self._uri, uri=True, timeout=5)
        try:
            connection.execute("PRAGMA query_only = ON")
            connection.set_authorizer(self._authorize)
            cursor = connection.execute(query, parameters)
            if cursor.description is None:
                raise SQLiteReadOnlyError("only read queries that return rows are allowed")
            columns = [item[0] for item in cursor.description]
            fetched = cursor.fetchmany(self.max_rows + 1)
            truncated = len(fetched) > self.max_rows
            rows = [
                {column: value for column, value in zip(columns, row)}
                for row in fetched[:self.max_rows]
            ]
            return {"columns": columns, "rows": rows, "truncated": truncated}
        finally:
            connection.close()

    def register_tools(self, registry: ToolRegistry) -> None:
        registry.register(
            "database_read_query",
            self._query,
            description="Execute a parameterized read-only query against the configured SQLite database",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "parameters": {"type": ["array", "object", "null"]},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        )
