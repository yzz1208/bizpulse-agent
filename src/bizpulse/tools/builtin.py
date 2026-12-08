"""Built-in Phase 1 tools: Schema inspection, AST-guarded SQL, and Knowledge Base search."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from bizpulse.db.engine import ReadOnlyDatabase
from bizpulse.guardrails.sql_guard import SQLGuardrail
from bizpulse.rag.hybrid import HybridKnowledgeRetriever
from bizpulse.sandbox.python_runner import PythonSandboxRunner
from bizpulse.tools.base import ToolDefinition, ToolRegistry


class EmptyArgs(BaseModel):
    """No arguments required."""


class DescribeTableArgs(BaseModel):
    table_name: str = Field(
        ...,
        description="Exact name of the table to inspect (e.g., 'orders', 'returns', 'logistics_events').",
    )


class RunSQLArgs(BaseModel):
    sql: str = Field(
        ...,
        description=(
            "A single read-only SQLite SELECT query against whitelisted tables. "
            "Aggregations, CTEs, JOINs, and GROUP BY are supported. DML/DDL is forbidden."
        ),
    )


class SearchKnowledgeArgs(BaseModel):
    query: str = Field(
        ...,
        description=(
            "Keywords or natural language question about metric definitions (e.g., Net GMV, "
            "return rate alert thresholds), return policy SOPs, or internal ops incident briefs."
        ),
    )
    top_k: int = Field(default=3, ge=1, le=8, description="Number of top document sections to return.")


class RunPythonAnalysisArgs(BaseModel):
    code: str = Field(
        ...,
        description=(
            "Safe Python analytics code using pre-loaded `data`, `df` (pandas DataFrame), "
            "`pd`, `np`, `plt`, `math`, `statistics`, and `save_chart(name)`. "
            "Assign structured summary output to variable `result` or print to stdout."
        ),
    )
    data_json: str = Field(
        default="[]",
        description="Optional JSON array of row objects (e.g. from SQL output) injected as `data` and `df`.",
    )


def search_knowledge_base(knowledge_dir: Path, query: str, top_k: int = 4) -> list[dict[str, Any]]:
    """Hybrid BM25 + Dense Vector + RRF retrieval over enterprise knowledge docs."""
    retriever = HybridKnowledgeRetriever(knowledge_dir=knowledge_dir)
    return [hit.to_dict() for hit in retriever.search(query=query, top_k=top_k)]


def build_default_tool_registry(
    db: ReadOnlyDatabase,
    guardrail: SQLGuardrail,
    knowledge_dir: Path,
    sandbox: PythonSandboxRunner | None = None,
    retriever: HybridKnowledgeRetriever | None = None,
) -> ToolRegistry:
    """Build the tool registry with DB introspection, AST-guarded SQL, Hybrid RAG, and Sandbox."""
    registry = ToolRegistry()
    kb_retriever = retriever or HybridKnowledgeRetriever(knowledge_dir=knowledge_dir)

    registry.register(
        ToolDefinition(
            name="list_tables",
            description="List all available business database tables and their row counts.",
            args_schema=EmptyArgs,
            handler=lambda _: db.list_tables(),
        )
    )

    registry.register(
        ToolDefinition(
            name="describe_table",
            description=(
                "Inspect the columns, data types, and sample rows of a specific business table. "
                "Always call this before writing SQL if you are unsure of column names or values."
            ),
            args_schema=DescribeTableArgs,
            handler=lambda args: db.describe_table(args.table_name),
        )
    )

    def _run_sql(args: RunSQLArgs) -> dict[str, Any]:
        validated = guardrail.validate(args.sql)
        result = db.execute_query(validated.safe_sql)
        return {
            "executed_sql": result.executed_sql,
            "referenced_tables": list(validated.referenced_tables),
            "limit_applied": validated.limit_applied,
            "row_count": result.row_count,
            "columns": result.columns,
            "rows": result.rows,
        }

    registry.register(
        ToolDefinition(
            name="run_readonly_sql",
            description=(
                "Validate and execute a read-only SQLite SELECT query against the business database. "
                "Returns columns, rows (capped by SQL_MAX_ROWS), and executed SQL. "
                "If a syntax or security error occurs, inspect the error and rewrite the query."
            ),
            args_schema=RunSQLArgs,
            handler=_run_sql,
        )
    )

    registry.register(
        ToolDefinition(
            name="search_knowledge_docs",
            description=(
                "Hybrid RAG search (BM25 + Dense Vector + RRF) over internal enterprise docs: "
                "official metric definitions (Net GMV, Repeat Purchase Rate, Return Rate alert "
                "thresholds, region mapping), return/ticket SOPs, and operational incident briefs."
            ),
            args_schema=SearchKnowledgeArgs,
            handler=lambda args: [
                hit.to_dict() for hit in kb_retriever.search(query=args.query, top_k=args.top_k)
            ],
        )
    )

    if sandbox is not None:
        def _run_python(args: RunPythonAnalysisArgs) -> dict[str, Any]:
            parsed_data = json.loads(args.data_json) if args.data_json.strip() else []
            res = sandbox.run(code=args.code, data=parsed_data)
            if not res.success:
                raise RuntimeError(res.error or res.stderr or "Python sandbox execution failed.")
            return res.to_dict()

        registry.register(
            ToolDefinition(
                name="run_python_analysis",
                description=(
                    "Execute AST-validated Python analytics code in an isolated sandbox with "
                    "pandas, numpy, and matplotlib (`df`, `data`, `save_chart`). Use for exact "
                    "MoM/YoY math, cost-benefit ledgers, statistics, and PNG chart generation."
                ),
                args_schema=RunPythonAnalysisArgs,
                handler=_run_python,
            )
        )

    return registry
