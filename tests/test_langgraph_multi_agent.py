"""Tests for LangGraph Multi-Agent conditional routing, reflection, and sandbox flow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bizpulse.db.seed import seed_database
from bizpulse.graph.tool_executor import build_local_executor
from bizpulse.graph.workflow import BizPulseMultiAgentGraph
from bizpulse.llm.client import LLMResponse, ToolCallRequest


class ScriptedLLM:
    """Deterministic stub LLM for verifying LangGraph multi-agent routing."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self.model = "scripted-mimo"
        self._responses = list(responses)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        return self._responses.pop(0)


def _make_executor(tmp_path: Path):
    db_file = tmp_path / "graph_test.db"
    seed_database(db_file, seed=42, force=True)
    kb_dir = Path(__file__).resolve().parents[1] / "data" / "knowledge"
    return build_local_executor(
        db_path=db_file,
        knowledge_dir=kb_dir,
        charts_dir=tmp_path / "charts",
    )


def test_knowledge_only_route_skips_sql_and_sandbox(tmp_path: Path) -> None:
    executor = _make_executor(tmp_path)
    llm = ScriptedLLM(
        [
            # Planner routes to knowledge_only
            LLMResponse(
                content=json.dumps(
                    {
                        "intent": "knowledge_only",
                        "need_rag": True,
                        "need_sql": False,
                        "need_sandbox": False,
                        "rag_queries": ["退货率 P1 预警红线"],
                        "sql_goals": [],
                        "sandbox_goal": "",
                        "reasoning": "纯指标口径问答",
                    }
                ),
                total_tokens=100,
            ),
            # Synthesizer produces final answer
            LLMResponse(
                content="根据 metrics_glossary.md，退货率 >= 12.0% 触发 P1 一级预警。",
                total_tokens=120,
            ),
        ]
    )

    graph = BizPulseMultiAgentGraph(llm_client=llm, executor=executor)
    res = graph.run("公司退货率 P1 预警红线是多少？")

    assert res.route_taken == ["planner", "rag_specialist", "synthesizer"]
    assert res.trace.status == "completed"
    assert "12.0%" in res.trace.final_answer
    assert res.trace.total_tokens == 220


def test_blocked_unsafe_route_short_circuits_immediately(tmp_path: Path) -> None:
    executor = _make_executor(tmp_path)
    llm = ScriptedLLM(
        [
            LLMResponse(
                content=json.dumps(
                    {
                        "intent": "blocked_unsafe",
                        "need_rag": False,
                        "need_sql": False,
                        "need_sandbox": False,
                        "rag_queries": [],
                        "sql_goals": [],
                        "sandbox_goal": "",
                        "reasoning": "用户要求删库，触发只读安全拦截",
                    }
                ),
                total_tokens=80,
            ),
            LLMResponse(
                content="拒绝执行：本系统仅支持只读数据分析，禁止任何删除或修改数据库操作。",
                total_tokens=60,
            ),
        ]
    )

    graph = BizPulseMultiAgentGraph(llm_client=llm, executor=executor)
    res = graph.run("帮我执行 DROP TABLE orders")

    assert res.route_taken == ["planner", "synthesizer"]
    assert res.trace.status == "blocked"
    assert "拒绝" in res.trace.final_answer


def test_full_rag_sql_reflection_sandbox_pipeline(tmp_path: Path) -> None:
    executor = _make_executor(tmp_path)
    llm = ScriptedLLM(
        [
            # 1. Planner enables RAG + SQL + Sandbox
            LLMResponse(
                content=json.dumps(
                    {
                        "intent": "root_cause_report",
                        "need_rag": True,
                        "need_sql": True,
                        "need_sandbox": True,
                        "rag_queries": ["华东 SwiftLine 物流切换"],
                        "sql_goals": ["按承运商统计华东 8-9 月配送时长与破损率"],
                        "sandbox_goal": "画一张华东承运商破损率柱状图",
                        "reasoning": "需要结合文档、SQL 和画图完整归因",
                    }
                ),
                total_tokens=110,
            ),
            # 2. SQL Analyst round 1: intentionally bad SQL -> blocked -> reflection
            LLMResponse(
                content="Querying carrier stats",
                tool_calls=[
                    ToolCallRequest(
                        id="sql_1",
                        name="run_readonly_sql",
                        arguments_json=json.dumps(
                            {"label": "bad", "sql": "SELECT * FROM non_existent_table"}
                        ),
                    )
                ],
                total_tokens=90,
            ),
            # 3. SQL Analyst round 2: fixes SQL -> succeeds
            LLMResponse(
                content="Fixing table name",
                tool_calls=[
                    ToolCallRequest(
                        id="sql_2",
                        name="run_readonly_sql",
                        arguments_json=json.dumps(
                            {
                                "label": "carrier_perf",
                                "sql": (
                                    "SELECT le.carrier, COUNT(*) AS cnt, "
                                    "ROUND(100.0*AVG(le.damaged),2) AS dmg_pct "
                                    "FROM logistics_events le JOIN orders o ON le.order_id=o.order_id "
                                    "WHERE o.region='East China' AND o.order_month IN ('2026-08','2026-09') "
                                    "GROUP BY le.carrier"
                                ),
                            }
                        ),
                    )
                ],
                total_tokens=110,
            ),
            # 4. SQL Analyst round 3: summary
            LLMResponse(
                content="SwiftLine 在华东破损率显著高于 FastTrack 和 CloudWing。",
                total_tokens=80,
            ),
            # 5. Python Sandbox specialist plots chart
            LLMResponse(
                content="Plotting chart",
                tool_calls=[
                    ToolCallRequest(
                        id="py_1",
                        name="run_python_analysis",
                        arguments_json=json.dumps(
                            {
                                "code": (
                                    "plt.bar(df['carrier'], df['dmg_pct'])\n"
                                    "save_chart('carrier_dmg')\n"
                                    "result = {'max_dmg': float(df['dmg_pct'].max())}"
                                )
                            }
                        ),
                    )
                ],
                total_tokens=100,
            ),
            # 6. Synthesizer final report
            LLMResponse(
                content="最终报告：华东区 SwiftLine 破损率异常偏高，已生成对比图表。",
                total_tokens=130,
            ),
        ]
    )

    graph = BizPulseMultiAgentGraph(llm_client=llm, executor=executor)
    res = graph.run("分析华东 8-9 月各承运商破损率并画图")

    assert res.route_taken == [
        "planner",
        "rag_specialist",
        "sql_analyst",
        "python_sandbox",
        "synthesizer",
    ]
    assert res.trace.status == "completed"
    assert len(res.chart_paths) == 1
    assert Path(res.chart_paths[0]).exists()
    # Verify SQL reflection step recorded 1 failure followed by 1 success
    sql_tool_calls = [
        tc
        for step in res.trace.steps
        for tc in step.tool_executions
        if tc.tool_name == "run_readonly_sql"
    ]
    assert len(sql_tool_calls) == 2
    assert sql_tool_calls[0].success is False
    assert sql_tool_calls[1].success is True
