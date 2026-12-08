"""Read-only SQLite execution engine with schema introspection."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class QueryResult:
    """Structured result of a read-only SQL query."""

    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    executed_sql: str


class ReadOnlyDatabase:
    """SQLite read-only connection wrapper enforcing URI mode=ro and query_only."""

    ALLOWED_TABLES: frozenset[str] = frozenset(
        {
            "users",
            "products",
            "orders",
            "order_items",
            "returns",
            "logistics_events",
        }
    )

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Database not found at {self.db_path}. Run seed_database first."
            )

    def _connect_ro(self) -> sqlite3.Connection:
        uri = f"{self.db_path.as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")
        return conn

    def list_tables(self) -> list[dict[str, Any]]:
        """List allowed business tables with row counts."""
        with self._connect_ro() as conn:
            tables = []
            for table_name in sorted(self.ALLOWED_TABLES):
                count = conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0]
                tables.append({"table": table_name, "row_count": count})
            return tables

    def describe_table(self, table_name: str, sample_rows: int = 3) -> dict[str, Any]:
        """Return DDL columns and a few sample rows for a whitelisted table."""
        if table_name not in self.ALLOWED_TABLES:
            raise ValueError(
                f"Unknown or disallowed table '{table_name}'. "
                f"Allowed tables: {sorted(self.ALLOWED_TABLES)}"
            )
        with self._connect_ro() as conn:
            cols_raw = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
            columns = [
                {
                    "name": row["name"],
                    "type": row["type"],
                    "nullable": not bool(row["notnull"]),
                    "primary_key": bool(row["pk"]),
                }
                for row in cols_raw
            ]
            samples = [
                dict(row)
                for row in conn.execute(
                    f'SELECT * FROM "{table_name}" LIMIT ?', (sample_rows,)
                ).fetchall()
            ]
            return {
                "table": table_name,
                "columns": columns,
                "sample_rows": samples,
            }

    def execute_query(self, sql: str) -> QueryResult:
        """Execute a pre-validated SELECT SQL query in strict read-only mode."""
        with self._connect_ro() as conn:
            cursor = conn.execute(sql)
            columns = [desc[0] for desc in (cursor.description or [])]
            fetched = cursor.fetchall()
            rows = [dict(row) for row in fetched]
            return QueryResult(
                columns=columns,
                rows=rows,
                row_count=len(rows),
                executed_sql=sql,
            )
