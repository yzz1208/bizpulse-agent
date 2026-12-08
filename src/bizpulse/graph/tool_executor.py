"""Transport-agnostic tool executor decoupling LangGraph agents from Direct vs MCP calls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from bizpulse.db.engine import ReadOnlyDatabase
from bizpulse.guardrails.sql_guard import SQLGuardError, SQLGuardrail
from bizpulse.mcp_server.client import MCPToolBridge
from bizpulse.rag.hybrid import HybridKnowledgeRetriever
from bizpulse.sandbox.python_runner import PythonSandboxRunner


class AnalyticsToolExecutor(Protocol):
    """Unified interface for executing analytics tools locally or over MCP."""

    @property
    def transport_name(self) -> str: ...

    def list_tables(self) -> dict[str, Any]: ...

    def describe_table(self, table_name: str) -> dict[str, Any]: ...

    def get_compact_schema_summary(self) -> str: ...

    def run_readonly_sql(self, sql: str) -> dict[str, Any]: ...

    def search_knowledge_docs(self, query: str, top_k: int = 4) -> dict[str, Any]: ...

    def run_python_analysis(self, code: str, data: Any = None) -> dict[str, Any]: ...


class LocalToolExecutor:
    """In-process analytics tool executor (fast local execution)."""

    def __init__(
        self,
        db: ReadOnlyDatabase,
        guardrail: SQLGuardrail,
        retriever: HybridKnowledgeRetriever,
        sandbox: PythonSandboxRunner,
    ) -> None:
        self.db = db
        self.guardrail = guardrail
        self.retriever = retriever
        self.sandbox = sandbox

    @property
    def transport_name(self) -> str:
        return "local"

    def list_tables(self) -> dict[str, Any]:
        return {"ok": True, "data": self.db.list_tables()}

    def describe_table(self, table_name: str) -> dict[str, Any]:
        try:
            return {"ok": True, "data": self.db.describe_table(table_name)}
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

    def get_compact_schema_summary(self) -> str:
        lines: list[str] = []
        for table in sorted(self.db.ALLOWED_TABLES):
            info = self.db.describe_table(table, sample_rows=1)
            cols = ", ".join(f"{c['name']}({c['type']})" for c in info["columns"])
            sample = info["sample_rows"][0] if info["sample_rows"] else {}
            lines.append(f"- {table}: {cols} | sample={json.dumps(sample, ensure_ascii=False)}")
        return "\n".join(lines)

    def run_readonly_sql(self, sql: str) -> dict[str, Any]:
        try:
            validated = self.guardrail.validate(sql)
            res = self.db.execute_query(validated.safe_sql)
            return {
                "ok": True,
                "data": {
                    "executed_sql": res.executed_sql,
                    "referenced_tables": list(validated.referenced_tables),
                    "limit_applied": validated.limit_applied,
                    "row_count": res.row_count,
                    "columns": res.columns,
                    "rows": res.rows,
                },
            }
        except (SQLGuardError, Exception) as exc:  # noqa: BLE001 - structured error for reflection
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def search_knowledge_docs(self, query: str, top_k: int = 4) -> dict[str, Any]:
        hits = [h.to_dict() for h in self.retriever.search(query=query, top_k=top_k)]
        return {"ok": True, "data": hits}

    def run_python_analysis(self, code: str, data: Any = None) -> dict[str, Any]:
        res = self.sandbox.run(code=code, data=data)
        if not res.success:
            return {"ok": False, "error": res.error or res.stderr, "data": res.to_dict()}
        return {"ok": True, "data": res.to_dict()}


class MCPToolExecutor:
    """Routes all analytics tool invocations over standard MCP v2 JSON-RPC stdio."""

    def __init__(self, bridge: MCPToolBridge) -> None:
        self.bridge = bridge

    @property
    def transport_name(self) -> str:
        return "mcp-stdio"

    def list_tables(self) -> dict[str, Any]:
        return self.bridge.call_tool("list_tables", {})

    def describe_table(self, table_name: str) -> dict[str, Any]:
        return self.bridge.call_tool("describe_table", {"table_name": table_name})

    def get_compact_schema_summary(self) -> str:
        raw = self.bridge.read_resource("bizpulse://schema")
        schema_dict = json.loads(raw)
        lines: list[str] = []
        for table, info in sorted(schema_dict.items()):
            cols = ", ".join(f"{c['name']}({c['type']})" for c in info["columns"])
            sample = info["sample_rows"][0] if info.get("sample_rows") else {}
            lines.append(f"- {table}: {cols} | sample={json.dumps(sample, ensure_ascii=False)}")
        return "\n".join(lines)

    def run_readonly_sql(self, sql: str) -> dict[str, Any]:
        return self.bridge.call_tool("run_readonly_sql", {"sql": sql})

    def search_knowledge_docs(self, query: str, top_k: int = 4) -> dict[str, Any]:
        return self.bridge.call_tool("search_knowledge_docs", {"query": query, "top_k": top_k})

    def run_python_analysis(self, code: str, data: Any = None) -> dict[str, Any]:
        data_json = json.dumps(data if data is not None else [], ensure_ascii=False, default=str)
        return self.bridge.call_tool(
            "run_python_analysis",
            {"code": code, "data_json": data_json},
            timeout=30.0,
        )


def build_local_executor(
    db_path: Path,
    knowledge_dir: Path,
    charts_dir: Path,
    sql_max_rows: int = 100,
    sandbox_timeout_seconds: float = 15.0,
) -> LocalToolExecutor:
    """Convenience factory for LocalToolExecutor."""
    db = ReadOnlyDatabase(db_path)
    guardrail = SQLGuardrail(allowed_tables=db.ALLOWED_TABLES, max_rows=sql_max_rows)
    retriever = HybridKnowledgeRetriever(knowledge_dir=knowledge_dir)
    sandbox = PythonSandboxRunner(charts_dir=charts_dir, timeout_seconds=sandbox_timeout_seconds)
    return LocalToolExecutor(db=db, guardrail=guardrail, retriever=retriever, sandbox=sandbox)
