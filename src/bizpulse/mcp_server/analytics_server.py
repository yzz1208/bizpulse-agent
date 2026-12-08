"""Standalone MCP Server (Model Context Protocol v2) exposing BizPulse analytics tools.

Tools exposed via JSON-RPC:
- list_tables
- describe_table
- run_readonly_sql (sqlglot AST-guarded + SQLite read-only URI)
- search_knowledge_docs (Hybrid BM25 + Dense Vector + RRF)
- run_python_analysis (AST-guarded isolated Python sandbox + chart export)

Resources exposed:
- bizpulse://schema
- bizpulse://knowledge/index
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from bizpulse.config import get_settings
from bizpulse.db.engine import ReadOnlyDatabase
from bizpulse.db.seed import seed_database
from bizpulse.guardrails.sql_guard import SQLGuardError, SQLGuardrail
from bizpulse.rag.hybrid import HybridKnowledgeRetriever
from bizpulse.sandbox.python_runner import PythonSandboxRunner


def create_analytics_mcp_server(
    db_path: Path | None = None,
    knowledge_dir: Path | None = None,
    charts_dir: Path | None = None,
    sql_max_rows: int | None = None,
) -> MCPServer:
    """Create and configure the BizPulse Analytics MCPServer instance."""
    settings = get_settings()
    resolved_db = (db_path or settings.resolve_path(settings.db_path)).resolve()
    resolved_kb = (knowledge_dir or settings.resolve_path(settings.knowledge_dir)).resolve()
    resolved_charts = (charts_dir or settings.resolve_path(settings.charts_dir)).resolve()
    max_rows = sql_max_rows or settings.sql_max_rows

    if not resolved_db.exists():
        seed_database(resolved_db)

    db = ReadOnlyDatabase(resolved_db)
    guardrail = SQLGuardrail(allowed_tables=db.ALLOWED_TABLES, max_rows=max_rows)
    retriever = HybridKnowledgeRetriever(knowledge_dir=resolved_kb)
    sandbox = PythonSandboxRunner(
        charts_dir=resolved_charts,
        timeout_seconds=settings.sandbox_timeout_seconds,
    )

    server = MCPServer(
        name="bizpulse-analytics",
        instructions=(
            "Enterprise analytics MCP server providing read-only SQLite queries "
            "(AST-guarded), Hybrid BM25+Vector knowledge retrieval, and an isolated "
            "Python statistical/charting sandbox."
        ),
        log_level="WARNING",
    )

    @server.tool(
        name="list_tables",
        description="List all whitelisted enterprise database tables and their row counts.",
    )
    def list_tables() -> str:
        return json.dumps({"ok": True, "data": db.list_tables()}, ensure_ascii=False)

    @server.tool(
        name="describe_table",
        description="Inspect columns, data types, and sample rows of a specific whitelisted table.",
    )
    def describe_table(table_name: str) -> str:
        try:
            data = db.describe_table(table_name)
            return json.dumps({"ok": True, "data": data}, ensure_ascii=False, default=str)
        except ValueError as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    @server.tool(
        name="run_readonly_sql",
        description=(
            "Validate via sqlglot AST guardrail and execute a single read-only SELECT SQL query "
            "against the business SQLite database."
        ),
    )
    def run_readonly_sql(sql: str) -> str:
        try:
            validated = guardrail.validate(sql)
            result = db.execute_query(validated.safe_sql)
            payload: dict[str, Any] = {
                "ok": True,
                "data": {
                    "executed_sql": result.executed_sql,
                    "referenced_tables": list(validated.referenced_tables),
                    "limit_applied": validated.limit_applied,
                    "row_count": result.row_count,
                    "columns": result.columns,
                    "rows": result.rows,
                },
            }
            return json.dumps(payload, ensure_ascii=False, default=str)
        except (SQLGuardError, Exception) as exc:  # noqa: BLE001 - structured MCP error payload
            return json.dumps(
                {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False,
            )

    @server.tool(
        name="search_knowledge_docs",
        description=(
            "Hybrid RAG retrieval (BM25 + Dense Vector + RRF) over internal enterprise docs "
            "(metric glossary, return/ticket SOPs, operational incident briefs)."
        ),
    )
    def search_knowledge_docs(query: str, top_k: int = 4) -> str:
        bounded_k = max(1, min(8, top_k))
        hits = [hit.to_dict() for hit in retriever.search(query=query, top_k=bounded_k)]
        return json.dumps({"ok": True, "data": hits}, ensure_ascii=False)

    @server.tool(
        name="run_python_analysis",
        description=(
            "Run AST-validated Python analytics code inside an isolated subprocess sandbox "
            "with pre-loaded `data`, `df` (pandas DataFrame), `pd`, `np`, `plt`, and `save_chart`."
        ),
    )
    def run_python_analysis(code: str, data_json: str = "[]") -> str:
        try:
            parsed_data = json.loads(data_json) if data_json.strip() else []
        except json.JSONDecodeError as exc:
            return json.dumps(
                {"ok": False, "error": f"Invalid data_json: {exc}"},
                ensure_ascii=False,
            )
        res = sandbox.run(code=code, data=parsed_data)
        if not res.success:
            return json.dumps(
                {"ok": False, "error": res.error or res.stderr, "data": res.to_dict()},
                ensure_ascii=False,
                default=str,
            )
        return json.dumps({"ok": True, "data": res.to_dict()}, ensure_ascii=False, default=str)

    @server.resource(
        "bizpulse://schema",
        name="database-schema",
        description="Complete JSON schema of all whitelisted BizPulse business tables.",
        mime_type="application/json",
    )
    def read_schema_resource() -> str:
        full_schema = {
            table: db.describe_table(table, sample_rows=1)
            for table in sorted(db.ALLOWED_TABLES)
        }
        return json.dumps(full_schema, ensure_ascii=False, indent=2, default=str)

    @server.resource(
        "bizpulse://knowledge/index",
        name="knowledge-index",
        description="Index of internal knowledge markdown documents and chunk counts.",
        mime_type="application/json",
    )
    def read_knowledge_index() -> str:
        counts: dict[str, int] = {}
        for chunk in retriever.chunks:
            counts[chunk.source] = counts.get(chunk.source, 0) + 1
        return json.dumps(
            {"total_chunks": len(retriever.chunks), "documents": counts},
            ensure_ascii=False,
            indent=2,
        )

    return server


def main() -> None:
    """Run BizPulse Analytics MCP server over stdio transport."""
    server = create_analytics_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
