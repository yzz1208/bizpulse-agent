"""AST-based SQL security guardrail using sqlglot.

Enforces strict read-only querying:
- Single statement only (blocks stacked queries like `SELECT 1; DROP TABLE orders`)
- Root statement must be SELECT / UNION
- Blocks all DDL/DML/admin AST nodes anywhere in the tree
- Validates all referenced physical tables against an explicit whitelist (CTE-aware)
- Automatically injects or clamps LIMIT to prevent context/memory blowup
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


class SQLGuardError(ValueError):
    """Raised when a SQL query violates security or syntax policies."""


@dataclass(frozen=True)
class SQLGuardResult:
    """Validated and normalized SQL output."""

    safe_sql: str
    referenced_tables: tuple[str, ...]
    limit_applied: bool
    limit_value: int


class SQLGuardrail:
    """Production-grade AST validator for LLM-generated SQLite queries."""

    FORBIDDEN_NODE_TYPES: tuple[type[exp.Expression], ...] = (
        exp.Insert,
        exp.Update,
        exp.Delete,
        exp.Drop,
        exp.Alter,
        exp.Create,
        exp.Command,
        exp.Pragma,
        exp.Merge,
        exp.Transaction,
        exp.Commit,
        exp.Rollback,
        exp.Grant,
        exp.Revoke,
    )

    FORBIDDEN_FUNCTIONS: frozenset[str] = frozenset(
        {
            "load_extension",
            "fts3_tokenizer",
            "edit",
            "writefile",
            "readfile",
        }
    )

    def __init__(
        self,
        allowed_tables: set[str] | frozenset[str],
        max_rows: int = 100,
    ) -> None:
        self.allowed_tables = frozenset(t.lower() for t in allowed_tables)
        self.max_rows = max(1, max_rows)

    def validate(self, raw_sql: str) -> SQLGuardResult:
        """Parse, validate, and normalize a SQL string into a safe SELECT query."""
        sql = raw_sql.strip()
        if not sql:
            raise SQLGuardError("SQL query must not be empty.")

        # Strip optional markdown code fences if an LLM accidentally wraps SQL
        if sql.startswith("```"):
            lines = [line for line in sql.splitlines() if not line.strip().startswith("```")]
            sql = "\n".join(lines).strip()

        try:
            parsed_statements = sqlglot.parse(sql, read="sqlite")
        except ParseError as exc:
            raise SQLGuardError(f"SQL syntax error: {exc}") from exc

        statements = [stmt for stmt in parsed_statements if stmt is not None]
        if len(statements) != 1:
            raise SQLGuardError(
                f"Expected exactly 1 SQL statement, got {len(statements)}. "
                "Multi-statement SQL is forbidden."
            )

        stmt = statements[0]

        # Root must be a read-only query (SELECT or set operation like UNION)
        if not isinstance(stmt, (exp.Select, exp.Union)):
            raise SQLGuardError(
                f"Only SELECT/UNION read-only queries are allowed; got {type(stmt).__name__}."
            )

        # Walk the full AST to block embedded DDL/DML/PRAGMA/Command nodes
        for node in stmt.walk():
            if isinstance(node, self.FORBIDDEN_NODE_TYPES):
                raise SQLGuardError(
                    f"Forbidden SQL operation detected: {type(node).__name__}."
                )
            if isinstance(node, exp.Anonymous) and node.name.lower() in self.FORBIDDEN_FUNCTIONS:
                raise SQLGuardError(f"Forbidden SQL function detected: {node.name}.")

        # Collect CTE names so they are not confused with physical tables
        cte_names = {
            cte.alias_or_name.lower()
            for cte in stmt.find_all(exp.CTE)
            if cte.alias_or_name
        }

        referenced_tables: set[str] = set()
        for table in stmt.find_all(exp.Table):
            table_name = table.name.lower()
            if not table_name or table_name in cte_names:
                continue
            if table.db:
                raise SQLGuardError(
                    f"Cross-schema/attached database access '{table.db}.{table_name}' is forbidden."
                )
            if table_name not in self.allowed_tables:
                raise SQLGuardError(
                    f"Table '{table_name}' is not in the allowed whitelist: "
                    f"{sorted(self.allowed_tables)}."
                )
            referenced_tables.add(table_name)

        # Enforce top-level LIMIT <= self.max_rows
        limit_applied = False
        limit_value = self.max_rows
        limit_node = stmt.args.get("limit")

        if limit_node is None:
            stmt = stmt.limit(self.max_rows)
            limit_applied = True
        else:
            existing_expr = limit_node.expression
            if isinstance(existing_expr, exp.Literal) and existing_expr.is_int:
                existing_val = int(existing_expr.this)
                if existing_val > self.max_rows or existing_val <= 0:
                    stmt = stmt.limit(self.max_rows)
                    limit_applied = True
                    limit_value = self.max_rows
                else:
                    limit_value = existing_val
            else:
                stmt = stmt.limit(self.max_rows)
                limit_applied = True

        safe_sql = stmt.sql(dialect="sqlite")
        return SQLGuardResult(
            safe_sql=safe_sql,
            referenced_tables=tuple(sorted(referenced_tables)),
            limit_applied=limit_applied,
            limit_value=limit_value,
        )
