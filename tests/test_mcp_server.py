"""Real end-to-end MCP v2 Client <-> Server integration test over stdio JSON-RPC."""

from __future__ import annotations

import json
from pathlib import Path

from bizpulse.db.seed import seed_database
from bizpulse.mcp_server.client import MCPToolBridge


def test_mcp_stdio_tool_discovery_and_execution(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    db_file = tmp_path / "mcp_test.db"
    charts_dir = tmp_path / "charts"
    seed_database(db_file, seed=42, force=True)

    env_overrides = {
        "DB_PATH": str(db_file),
        "CHARTS_DIR": str(charts_dir),
    }

    with MCPToolBridge(cwd=project_root, extra_env=env_overrides) as bridge:
        discovered = {t["name"] for t in bridge.discovered_tools}
        assert {
            "list_tables",
            "describe_table",
            "run_readonly_sql",
            "search_knowledge_docs",
            "run_python_analysis",
        } <= discovered

        # 1. Read MCP resource
        schema_json = json.loads(bridge.read_resource("bizpulse://schema"))
        assert "orders" in schema_json
        assert "logistics_events" in schema_json

        # 2. Call list_tables via MCP
        tables_res = bridge.call_tool("list_tables")
        assert tables_res["ok"] is True
        assert len(tables_res["data"]) == 6

        # 3. Call run_readonly_sql with valid SELECT
        sql_res = bridge.call_tool(
            "run_readonly_sql",
            {"sql": "SELECT COUNT(*) AS cnt FROM orders"},
        )
        assert sql_res["ok"] is True
        assert sql_res["data"]["rows"][0]["cnt"] == 2800

        # 4. Call run_readonly_sql with forbidden DROP TABLE -> blocked by AST guardrail
        blocked = bridge.call_tool("run_readonly_sql", {"sql": "DROP TABLE orders"})
        assert blocked["ok"] is False
        assert "SQLGuardError" in blocked["error"]

        # 5. Call Hybrid RAG search via MCP
        rag_res = bridge.call_tool(
            "search_knowledge_docs",
            {"query": "P1 一级预警 退货率", "top_k": 2},
        )
        assert rag_res["ok"] is True
        assert rag_res["data"][0]["source"] == "metrics_glossary.md"

        # 6. Call Python Sandbox via MCP
        py_res = bridge.call_tool(
            "run_python_analysis",
            {
                "code": "result = {'sum_val': int(df['v'].sum())}",
                "data_json": json.dumps([{"v": 10}, {"v": 32}]),
            },
        )
        assert py_res["ok"] is True
        assert py_res["data"]["result"]["sum_val"] == 42
