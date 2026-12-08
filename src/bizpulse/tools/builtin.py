"""Built-in Phase 1 tools: Schema inspection, AST-guarded SQL, and Knowledge Base search."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from bizpulse.db.engine import ReadOnlyDatabase
from bizpulse.guardrails.sql_guard import SQLGuardrail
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


def _tokenize_bilingual(text: str) -> set[str]:
    """Extract lowercase ASCII word tokens + Chinese character unigrams/bigrams."""
    text_lower = text.lower()
    ascii_tokens = set(re.findall(r"[a-z0-9_]+", text_lower))
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", text_lower)
    cjk_tokens: set[str] = set()
    for run in cjk_runs:
        for ch in run:
            cjk_tokens.add(ch)
        for i in range(len(run) - 1):
            cjk_tokens.add(run[i : i + 2])
    return ascii_tokens | cjk_tokens


def _load_markdown_sections(knowledge_dir: Path) -> list[dict[str, str]]:
    """Split markdown files in knowledge_dir into titled sections for grounded retrieval."""
    sections: list[dict[str, str]] = []
    if not knowledge_dir.exists():
        return sections

    for md_file in sorted(knowledge_dir.glob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        lines = content.splitlines()
        doc_title = md_file.stem
        current_heading = doc_title
        buffer: list[str] = []

        for line in lines:
            if line.startswith("# "):
                body = "\n".join(buffer).strip()
                if body:
                    sections.append(
                        {"source": md_file.name, "section": current_heading, "content": body}
                    )
                doc_title = line[2:].strip()
                current_heading = doc_title
                buffer = [line]
            elif line.startswith(("## ", "### ")):
                body = "\n".join(buffer).strip()
                if body:
                    sections.append(
                        {"source": md_file.name, "section": current_heading, "content": body}
                    )
                current_heading = f"{doc_title} > {line.lstrip('#').strip()}"
                buffer = [line]
            else:
                buffer.append(line)
        body = "\n".join(buffer).strip()
        if body:
            sections.append({"source": md_file.name, "section": current_heading, "content": body})
    return sections


def search_knowledge_base(knowledge_dir: Path, query: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Lightweight bilingual lexical search over markdown sections with source citations."""
    sections = _load_markdown_sections(knowledge_dir)
    if not sections:
        return []

    query_tokens = _tokenize_bilingual(query)
    scored: list[tuple[float, dict[str, str]]] = []

    for sec in sections:
        haystack = f"{sec['source']} {sec['section']}\n{sec['content']}"
        doc_tokens = _tokenize_bilingual(haystack)
        if not doc_tokens:
            continue

        overlap = query_tokens & doc_tokens
        if not overlap:
            continue

        # Weight 2-char CJK bigrams and longer English terms higher than single CJK chars
        score = sum(2.5 if len(tok) >= 2 else 0.5 for tok in overlap)
        # Boost exact query phrase match
        if query.strip().lower() in haystack.lower():
            score += 5.0
        # Slight length normalization
        score = round(score / (1.0 + len(doc_tokens) / 300.0), 3)
        scored.append((score, sec))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "score": score,
            "source": sec["source"],
            "section": sec["section"],
            "content": sec["content"],
        }
        for score, sec in scored[:top_k]
    ]


def build_default_tool_registry(
    db: ReadOnlyDatabase,
    guardrail: SQLGuardrail,
    knowledge_dir: Path,
) -> ToolRegistry:
    """Build the Phase 1 tool registry with DB introspection, guarded SQL, and KB search."""
    registry = ToolRegistry()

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
                "Search internal enterprise knowledge documents: official metric definitions "
                "(Net GMV, Repeat Purchase Rate, Return Rate alert thresholds, region mapping), "
                "return/ticket SOPs, and internal operational incident briefs."
            ),
            args_schema=SearchKnowledgeArgs,
            handler=lambda args: search_knowledge_base(
                knowledge_dir=knowledge_dir,
                query=args.query,
                top_k=args.top_k,
            ),
        )
    )

    return registry
