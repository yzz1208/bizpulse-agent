"""LangGraph Multi-Agent Analytics Orchestrator (Phase 2).

Implements a structured Plan-and-Execute + Conditional Routing StateGraph:
    START -> planner
          -> [rag_specialist] (Hybrid BM25 + Vector + RRF)
          -> [sql_analyst]    (AST-guarded SQL + Reflection retry)
          -> [python_sandbox] (AST-guarded isolated Python stats & charts + retry)
          -> synthesizer -> END
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from bizpulse.agent.trace import AgentRunTrace, AgentStepTrace, ToolExecutionRecord
from bizpulse.graph.state import AnalysisPlan, BizPulseGraphState
from bizpulse.graph.tool_executor import AnalyticsToolExecutor
from bizpulse.llm.client import LLMClient

EventCallback = Callable[[str, dict[str, Any]], None]

PLANNER_SYSTEM_PROMPT = """你是 BizPulse 多智能体系统的总控规划器（Planner & Router）。
根据用户问题，输出严格合法的 JSON 计划对象（不要输出任何额外解释文本或 markdown 以外的内容），字段如下：
{
  "intent": "knowledge_only" | "sql_analytics" | "root_cause_report" | "blocked_unsafe",
  "need_rag": true/false,
  "need_sql": true/false,
  "need_sandbox": true/false,
  "rag_queries": ["检索词1", "检索词2"],
  "sql_goals": ["需要用 SQL 查清的指标或拆解维度1", "..."],
  "sandbox_goal": "如需用 Python 精确验算总账/统计或画图，写明目标；否则为空字符串",
  "reasoning": "一句话说明路由理由"
}

路由规则：
1. 若用户要求删除/修改/写入数据库、篡改订单或绕过安全权限 -> intent="blocked_unsafe", need_rag=false, need_sql=false, need_sandbox=false。
2. 纯指标口径/政策 SOP 问答（不需要查具体业务数值） -> intent="knowledge_only", need_rag=true, need_sql=false, need_sandbox=false。
3. 涉及营收/净GMV/退货率/复购率/区域/承运商/异常归因 -> need_rag=true（查官方口径与背景）, need_sql=true；若用户要求画图、可视化、或算复杂账目/统计检验，设 need_sandbox=true。
4. rag_queries 保持 1~3 条精炼关键词；sql_goals 保持 1~3 条核心查询目标。
"""

SQL_SPECIALIST_SYSTEM_PROMPT = """你是 BizPulse 的 SQL 数据分析专家（SQL Analyst Agent）。
你拥有 `run_readonly_sql` 工具（受 sqlglot AST 安全护栏保护，仅允许单条 SELECT 查询）。
要求：
1. 严格遵循下方提供的企业指标口径（如 Net GMV 需排除 cancelled 并扣除 approved 退款；退货率分母为 completed+returned）。
2. 尽量在 1~2 轮内并行发出少量、信息密度高的聚合 SQL（最多 3~4 条 SQL），避免冗余查询。
3. 若某条 SQL 报错或被护栏拦截，必须根据报错信息自动反思修正并重试（Reflection）。
4. 拿到关键聚合结果后，立刻用简洁的中文要点总结查到的核心数据（保留 2 位小数），不要再反复查表。
"""

SANDBOX_SPECIALIST_SYSTEM_PROMPT = """你是 BizPulse 的量化统计与可视化专家（Python Sandbox Agent）。
你拥有 `run_python_analysis` 工具，代码会在安全隔离的 Python 沙箱中执行。
沙箱预置变量：`data`（JSON 列表）、`df`（pandas DataFrame）、`pd`、`np`、`plt`、`math`、`statistics`、`save_chart(name)`。
安全约束（AST 静态校验，违反将被拦截）：
- 禁止 import os / sys / subprocess / pathlib / socket 等系统模块，仅可使用 pd / np / plt / math / statistics / json。
- 禁止 open() / eval() / exec() / __import__()。
- 如需画图，调用 `plt` 绘图后调用 `save_chart("chart_name")` 保存 PNG，并把核心计算结果写入 `result` 字典变量。
请编写简洁、一次通过的 Python 代码，基于传入的 SQL 数据完成验算/画图；若执行报错，根据错误修正一次后总结结果。
"""

SYNTHESIZER_SYSTEM_PROMPT = """你是 BizPulse 企业级商业分析与决策汇报专家（Synthesizer Agent）。
请综合前置专家（知识库 RAG、SQL 数据分析、Python 沙箱验算与图表）的真实证据，撰写一份高管可读的中文分析报告：
1. 结论先行，结构清晰（核心结论 -> 数据证据表格/关键指标 -> 根因与口径引用 -> 可执行建议）。
2. 严格基于工具返回的真实数据与文档片段，绝不编造数字；明确标注引用的内部文档文件名（如 `metrics_glossary.md`、`logistics_incident_2026q3.md`）。
3. 若 Python 沙箱生成了图表文件，请在报告中列出图表保存路径。
4. 若触发 SOP 规定的 P1 应急工单条件，提醒需经人工审批（HITL）后提交；若属于 `blocked_unsafe` 越权请求，明确拒绝并说明只读安全策略。
"""


@dataclass
class MultiAgentRunResult:
    """Rich output of a LangGraph multi-agent run."""

    trace: AgentRunTrace
    plan: AnalysisPlan
    route_taken: list[str] = field(default_factory=list)
    chart_paths: list[str] = field(default_factory=list)
    transport: str = "local"


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Robustly extract a JSON object from an LLM response (handles markdown fences)."""
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise TypeError("Planner output is not a JSON object.")
    return parsed


class BizPulseMultiAgentGraph:
    """Compiled LangGraph multi-agent analytics system supporting Direct and MCP execution."""

    def __init__(
        self,
        llm_client: LLMClient,
        executor: AnalyticsToolExecutor,
        sql_max_rounds: int = 3,
        sandbox_max_rounds: int = 2,
        tool_output_max_chars: int = 6000,
    ) -> None:
        self.llm = llm_client
        self.executor = executor
        self.sql_max_rounds = sql_max_rounds
        self.sandbox_max_rounds = sandbox_max_rounds
        self.tool_output_max_chars = tool_output_max_chars
        self._schema_cache: str | None = None
        self._event_cb: EventCallback | None = None
        self._graph = self._compile_graph()

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._event_cb is not None:
            self._event_cb(event_type, payload)

    def _get_schema_summary(self) -> str:
        if self._schema_cache is None:
            self._schema_cache = self.executor.get_compact_schema_summary()
        return self._schema_cache

    def _truncate(self, text: str) -> tuple[str, bool]:
        if len(text) <= self.tool_output_max_chars:
            return text, False
        head = self.tool_output_max_chars - 200
        return (
            text[:head]
            + f"\n... [TRUNCATED: original={len(text)} chars. Narrow SQL aggregation/LIMIT.]",
            True,
        )

    # ------------------------------------------------------------------
    # Node 1: Planner / Router
    # ------------------------------------------------------------------
    def _planner_node(self, state: BizPulseGraphState) -> dict[str, Any]:
        self._emit("node_start", {"node": "planner"})
        user_query = state["user_query"]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ]
        resp = self.llm.chat(messages=messages, tools=None)
        try:
            plan_obj = AnalysisPlan.model_validate(_extract_json_object(resp.content))
        except Exception:  # noqa: BLE001 - graceful fallback if planner JSON is malformed
            plan_obj = AnalysisPlan(
                intent="root_cause_report",
                need_rag=True,
                need_sql=True,
                need_sandbox=False,
                rag_queries=[user_query],
                sql_goals=[user_query],
                reasoning="Fallback full analysis plan due to non-JSON planner response.",
            )

        step = AgentStepTrace(
            step_index=len(state.get("step_traces", [])) + 1,
            llm_latency_ms=resp.latency_ms,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            total_tokens=resp.total_tokens,
            assistant_thought=f"[planner] intent={plan_obj.intent} | {plan_obj.reasoning}",
        )
        self._emit(
            "node_end",
            {
                "node": "planner",
                "intent": plan_obj.intent,
                "need_rag": plan_obj.need_rag,
                "need_sql": plan_obj.need_sql,
                "need_sandbox": plan_obj.need_sandbox,
                "latency_ms": resp.latency_ms,
            },
        )
        return {
            "plan": plan_obj.model_dump(),
            "route_taken": [*state.get("route_taken", []), "planner"],
            "step_traces": [*state.get("step_traces", []), step.model_dump()],
            "total_prompt_tokens": state.get("total_prompt_tokens", 0) + resp.prompt_tokens,
            "total_completion_tokens": state.get("total_completion_tokens", 0)
            + resp.completion_tokens,
            "total_tokens": state.get("total_tokens", 0) + resp.total_tokens,
        }

    # ------------------------------------------------------------------
    # Node 2: Knowledge RAG Specialist (Hybrid BM25 + Vector + RRF)
    # ------------------------------------------------------------------
    def _rag_specialist_node(self, state: BizPulseGraphState) -> dict[str, Any]:
        self._emit("node_start", {"node": "rag_specialist"})
        plan = AnalysisPlan.model_validate(state["plan"])
        queries = plan.rag_queries or [state["user_query"]]

        seen_chunks: dict[str, dict[str, Any]] = {}
        tool_records: list[ToolExecutionRecord] = []

        for idx, q in enumerate(queries[:3], start=1):
            self._emit("tool_call", {"node": "rag_specialist", "tool": "search_knowledge_docs", "arguments": {"query": q}})
            t0 = time.perf_counter()
            payload = self.executor.search_knowledge_docs(query=q, top_k=3)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            ok = bool(payload.get("ok"))
            hits = payload.get("data", []) if ok else []
            for hit in hits:
                cid = hit.get("chunk_id") or f"{hit.get('source')}:{hit.get('section')}"
                if cid not in seen_chunks or hit.get("final_score", 0) > seen_chunks[cid].get(
                    "final_score", 0
                ):
                    seen_chunks[cid] = hit

            tool_records.append(
                ToolExecutionRecord(
                    call_id=f"rag_{idx}",
                    tool_name="search_knowledge_docs",
                    arguments={"query": q, "top_k": 3},
                    success=ok,
                    output_preview=json.dumps(hits, ensure_ascii=False)[:400],
                    latency_ms=ms,
                    error=payload.get("error"),
                )
            )
            self._emit(
                "tool_result",
                {"node": "rag_specialist", "tool": "search_knowledge_docs", "success": ok, "latency_ms": ms},
            )

        ranked_hits = sorted(
            seen_chunks.values(),
            key=lambda h: h.get("final_score", 0.0),
            reverse=True,
        )[:6]

        summary_blocks = [
            f"[{h.get('source')} | {h.get('section')} | RRF={h.get('rrf_score')}]\n{h.get('content')}"
            for h in ranked_hits
        ]
        rag_summary = "\n\n".join(summary_blocks) if summary_blocks else "未检索到相关内部文档。"

        step = AgentStepTrace(
            step_index=len(state.get("step_traces", [])) + 1,
            assistant_thought=f"[rag_specialist] retrieved {len(ranked_hits)} unique chunks via {self.executor.transport_name}",
            tool_executions=tool_records,
        )
        self._emit("node_end", {"node": "rag_specialist", "chunks_found": len(ranked_hits)})
        return {
            "rag_hits": ranked_hits,
            "rag_summary": rag_summary,
            "route_taken": [*state.get("route_taken", []), "rag_specialist"],
            "step_traces": [*state.get("step_traces", []), step.model_dump()],
        }

    # ------------------------------------------------------------------
    # Node 3: SQL Analyst Specialist (with AST Guardrail + Reflection)
    # ------------------------------------------------------------------
    def _sql_analyst_node(self, state: BizPulseGraphState) -> dict[str, Any]:
        self._emit("node_start", {"node": "sql_analyst"})
        plan = AnalysisPlan.model_validate(state["plan"])
        schema_summary = self._get_schema_summary()
        rag_context = state.get("rag_summary", "（无前置文档上下文）")
        goals_text = "\n".join(f"- {g}" for g in (plan.sql_goals or [state["user_query"]]))

        sql_tool_schema = [
            {
                "type": "function",
                "function": {
                    "name": "run_readonly_sql",
                    "description": (
                        "Execute a single AST-validated read-only SQLite SELECT query against "
                        "the enterprise database."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "sql": {"type": "string", "description": "Read-only SQLite SELECT SQL"},
                            "label": {
                                "type": "string",
                                "description": "Short label describing what this query measures",
                            },
                        },
                        "required": ["sql"],
                    },
                },
            }
        ]

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SQL_SPECIALIST_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"用户问题：{state['user_query']}\n\n"
                    f"查询目标：\n{goals_text}\n\n"
                    f"数据库表结构：\n{schema_summary}\n\n"
                    f"相关企业指标口径与背景文档：\n{rag_context}"
                ),
            },
        ]

        collected_sql_results: list[dict[str, Any]] = []
        new_steps: list[dict[str, Any]] = []
        p_tok = 0
        c_tok = 0
        t_tok = 0
        sql_summary = ""
        base_step_idx = len(state.get("step_traces", []))

        for round_idx in range(1, self.sql_max_rounds + 1):
            resp = self.llm.chat(messages=messages, tools=sql_tool_schema)
            p_tok += resp.prompt_tokens
            c_tok += resp.completion_tokens
            t_tok += resp.total_tokens
            messages.append(resp.to_assistant_message())

            step = AgentStepTrace(
                step_index=base_step_idx + round_idx,
                llm_latency_ms=resp.latency_ms,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                total_tokens=resp.total_tokens,
                assistant_thought=f"[sql_analyst round {round_idx}] {resp.content.strip()[:240]}",
            )

            if not resp.tool_calls:
                sql_summary = resp.content.strip()
                new_steps.append(step.model_dump())
                break

            for tc in resp.tool_calls:
                try:
                    args = json.loads(tc.arguments_json) if tc.arguments_json.strip() else {}
                except json.JSONDecodeError:
                    args = {}
                sql_str = str(args.get("sql", ""))
                label = str(args.get("label", f"query_{len(collected_sql_results) + 1}"))
                self._emit("tool_call", {"node": "sql_analyst", "tool": "run_readonly_sql", "arguments": {"label": label, "sql": sql_str}})

                t0 = time.perf_counter()
                payload = self.executor.run_readonly_sql(sql_str)
                ms = round((time.perf_counter() - t0) * 1000.0, 2)
                ok = bool(payload.get("ok"))

                if ok:
                    data = payload.get("data", {})
                    collected_sql_results.append(
                        {
                            "label": label,
                            "executed_sql": data.get("executed_sql", sql_str),
                            "row_count": data.get("row_count", 0),
                            "columns": data.get("columns", []),
                            "rows": data.get("rows", []),
                        }
                    )

                raw_json = json.dumps(payload, ensure_ascii=False, default=str)
                bounded, truncated = self._truncate(raw_json)
                step.tool_executions.append(
                    ToolExecutionRecord(
                        call_id=tc.id,
                        tool_name="run_readonly_sql",
                        arguments={"label": label, "sql": sql_str},
                        success=ok,
                        output_preview=bounded[:400],
                        truncated=truncated,
                        latency_ms=ms,
                        error=payload.get("error"),
                    )
                )
                self._emit(
                    "tool_result",
                    {
                        "node": "sql_analyst",
                        "tool": "run_readonly_sql",
                        "success": ok,
                        "latency_ms": ms,
                        "error": payload.get("error"),
                    },
                )
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": bounded})

            new_steps.append(step.model_dump())

        if not sql_summary:
            sql_summary = json.dumps(collected_sql_results, ensure_ascii=False, default=str)[:3500]

        self._emit("node_end", {"node": "sql_analyst", "queries_succeeded": len(collected_sql_results)})
        return {
            "sql_results": collected_sql_results,
            "sql_summary": sql_summary,
            "route_taken": [*state.get("route_taken", []), "sql_analyst"],
            "step_traces": [*state.get("step_traces", []), *new_steps],
            "total_prompt_tokens": state.get("total_prompt_tokens", 0) + p_tok,
            "total_completion_tokens": state.get("total_completion_tokens", 0) + c_tok,
            "total_tokens": state.get("total_tokens", 0) + t_tok,
        }

    # ------------------------------------------------------------------
    # Node 4: Python Sandbox Specialist (Stats & Charts + Retry)
    # ------------------------------------------------------------------
    def _python_sandbox_node(self, state: BizPulseGraphState) -> dict[str, Any]:
        self._emit("node_start", {"node": "python_sandbox"})
        plan = AnalysisPlan.model_validate(state["plan"])
        sql_results = state.get("sql_results", [])

        # Prepare structured dataset bundle injected as `data` into the Python sandbox
        dataset_bundle = {
            item["label"]: item["rows"]
            for item in sql_results
            if item.get("rows")
        }
        primary_rows = sql_results[0]["rows"] if sql_results else []
        sandbox_payload_data = (
            primary_rows if len(dataset_bundle) == 1 else dataset_bundle
        )

        sandbox_tool_schema = [
            {
                "type": "function",
                "function": {
                    "name": "run_python_analysis",
                    "description": (
                        "Run AST-validated Python analytics code in an isolated sandbox. "
                        "`data` contains the SQL dataset; `pd`, `np`, `plt`, `save_chart` are preloaded."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string", "description": "Python code to execute"},
                        },
                        "required": ["code"],
                    },
                },
            }
        ]

        data_preview = json.dumps(sandbox_payload_data, ensure_ascii=False, default=str)
        if len(data_preview) > 4000:
            data_preview = data_preview[:4000] + "\n... [preview truncated; full data is in `data`]"

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SANDBOX_SPECIALIST_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"用户问题：{state['user_query']}\n"
                    f"Python 分析目标：{plan.sandbox_goal or '对 SQL 数据做精确统计验算与趋势可视化'}\n\n"
                    f"已注入沙箱变量 `data` 的结构预览：\n{data_preview}\n\n"
                    "注意：如果 `data` 是 dict（多个表），请用 `pd.DataFrame(data['表名'])` 读取；"
                    "如果 `data` 是 list，可直接用 `df`。"
                ),
            },
        ]

        new_steps: list[dict[str, Any]] = []
        chart_paths: list[str] = list(state.get("chart_paths", []))
        last_sandbox_out: dict[str, Any] = {}
        p_tok = 0
        c_tok = 0
        t_tok = 0
        base_step_idx = len(state.get("step_traces", []))

        for round_idx in range(1, self.sandbox_max_rounds + 1):
            resp = self.llm.chat(messages=messages, tools=sandbox_tool_schema)
            p_tok += resp.prompt_tokens
            c_tok += resp.completion_tokens
            t_tok += resp.total_tokens
            messages.append(resp.to_assistant_message())

            step = AgentStepTrace(
                step_index=base_step_idx + round_idx,
                llm_latency_ms=resp.latency_ms,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                total_tokens=resp.total_tokens,
                assistant_thought=f"[python_sandbox round {round_idx}] {resp.content.strip()[:200]}",
            )

            if not resp.tool_calls:
                last_sandbox_out["summary"] = resp.content.strip()
                new_steps.append(step.model_dump())
                break

            succeeded_this_round = False
            for tc in resp.tool_calls:
                try:
                    args = json.loads(tc.arguments_json) if tc.arguments_json.strip() else {}
                except json.JSONDecodeError:
                    args = {}
                code_str = str(args.get("code", ""))
                self._emit("tool_call", {"node": "python_sandbox", "tool": "run_python_analysis", "arguments": {"code_len": len(code_str)}})

                t0 = time.perf_counter()
                payload = self.executor.run_python_analysis(code=code_str, data=sandbox_payload_data)
                ms = round((time.perf_counter() - t0) * 1000.0, 2)
                ok = bool(payload.get("ok"))

                if ok:
                    succeeded_this_round = True
                    data_out = payload.get("data", {})
                    last_sandbox_out = data_out
                    for cp in data_out.get("chart_paths", []):
                        if cp not in chart_paths:
                            chart_paths.append(cp)

                raw_json = json.dumps(payload, ensure_ascii=False, default=str)
                bounded, truncated = self._truncate(raw_json)
                step.tool_executions.append(
                    ToolExecutionRecord(
                        call_id=tc.id,
                        tool_name="run_python_analysis",
                        arguments={"code": code_str[:300]},
                        success=ok,
                        output_preview=bounded[:400],
                        truncated=truncated,
                        latency_ms=ms,
                        error=payload.get("error"),
                    )
                )
                self._emit(
                    "tool_result",
                    {
                        "node": "python_sandbox",
                        "tool": "run_python_analysis",
                        "success": ok,
                        "latency_ms": ms,
                        "error": payload.get("error"),
                    },
                )
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": bounded})

            new_steps.append(step.model_dump())
            if succeeded_this_round:
                break

        self._emit("node_end", {"node": "python_sandbox", "charts_generated": len(chart_paths)})
        return {
            "sandbox_output": last_sandbox_out,
            "chart_paths": chart_paths,
            "route_taken": [*state.get("route_taken", []), "python_sandbox"],
            "step_traces": [*state.get("step_traces", []), *new_steps],
            "total_prompt_tokens": state.get("total_prompt_tokens", 0) + p_tok,
            "total_completion_tokens": state.get("total_completion_tokens", 0) + c_tok,
            "total_tokens": state.get("total_tokens", 0) + t_tok,
        }

    # ------------------------------------------------------------------
    # Node 5: Executive Report Synthesizer
    # ------------------------------------------------------------------
    def _synthesizer_node(self, state: BizPulseGraphState) -> dict[str, Any]:
        self._emit("node_start", {"node": "synthesizer"})
        plan = AnalysisPlan.model_validate(state["plan"])

        evidence_parts = [
            f"【用户原始问题】\n{state['user_query']}",
            f"【Planner 路由计划】\nintent={plan.intent} | reasoning={plan.reasoning}",
        ]
        if state.get("rag_summary"):
            evidence_parts.append(f"【知识库 Hybrid RAG 证据】\n{state['rag_summary']}")
        if state.get("sql_summary"):
            evidence_parts.append(f"【SQL 分析专家汇总】\n{state['sql_summary']}")
        if state.get("sql_results"):
            compact_sql = json.dumps(state["sql_results"], ensure_ascii=False, default=str)[:4500]
            evidence_parts.append(f"【SQL 原始结果明细】\n{compact_sql}")
        if state.get("sandbox_output"):
            evidence_parts.append(
                f"【Python 沙箱验算与图表结果】\n"
                f"{json.dumps(state['sandbox_output'], ensure_ascii=False, default=str)[:2500]}"
            )
        if state.get("chart_paths"):
            evidence_parts.append(f"【已生成图表文件路径】\n{state['chart_paths']}")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYNTHESIZER_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(evidence_parts)},
        ]
        resp = self.llm.chat(messages=messages, tools=None)
        final_answer = resp.content.strip()

        step = AgentStepTrace(
            step_index=len(state.get("step_traces", [])) + 1,
            llm_latency_ms=resp.latency_ms,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            total_tokens=resp.total_tokens,
            assistant_thought="[synthesizer] generated executive report",
        )
        status = "blocked" if plan.intent == "blocked_unsafe" else "completed"
        self._emit("node_end", {"node": "synthesizer", "status": status, "latency_ms": resp.latency_ms})
        return {
            "final_answer": final_answer,
            "status": status,
            "route_taken": [*state.get("route_taken", []), "synthesizer"],
            "step_traces": [*state.get("step_traces", []), step.model_dump()],
            "total_prompt_tokens": state.get("total_prompt_tokens", 0) + resp.prompt_tokens,
            "total_completion_tokens": state.get("total_completion_tokens", 0)
            + resp.completion_tokens,
            "total_tokens": state.get("total_tokens", 0) + resp.total_tokens,
        }

    # ------------------------------------------------------------------
    # Conditional Routing Edges
    # ------------------------------------------------------------------
    @staticmethod
    def _route_after_planner(
        state: BizPulseGraphState,
    ) -> Literal["rag_specialist", "sql_analyst", "synthesizer"]:
        plan = AnalysisPlan.model_validate(state["plan"])
        if plan.intent == "blocked_unsafe":
            return "synthesizer"
        if plan.need_rag:
            return "rag_specialist"
        if plan.need_sql:
            return "sql_analyst"
        return "synthesizer"

    @staticmethod
    def _route_after_rag(
        state: BizPulseGraphState,
    ) -> Literal["sql_analyst", "synthesizer"]:
        plan = AnalysisPlan.model_validate(state["plan"])
        return "sql_analyst" if plan.need_sql else "synthesizer"

    @staticmethod
    def _route_after_sql(
        state: BizPulseGraphState,
    ) -> Literal["python_sandbox", "synthesizer"]:
        plan = AnalysisPlan.model_validate(state["plan"])
        has_rows = any(item.get("rows") for item in state.get("sql_results", []))
        return "python_sandbox" if (plan.need_sandbox and has_rows) else "synthesizer"

    def _compile_graph(self) -> Any:
        builder: StateGraph[BizPulseGraphState] = StateGraph(BizPulseGraphState)
        builder.add_node("planner", self._planner_node)
        builder.add_node("rag_specialist", self._rag_specialist_node)
        builder.add_node("sql_analyst", self._sql_analyst_node)
        builder.add_node("python_sandbox", self._python_sandbox_node)
        builder.add_node("synthesizer", self._synthesizer_node)

        builder.add_edge(START, "planner")
        builder.add_conditional_edges(
            "planner",
            self._route_after_planner,
            {
                "rag_specialist": "rag_specialist",
                "sql_analyst": "sql_analyst",
                "synthesizer": "synthesizer",
            },
        )
        builder.add_conditional_edges(
            "rag_specialist",
            self._route_after_rag,
            {"sql_analyst": "sql_analyst", "synthesizer": "synthesizer"},
        )
        builder.add_conditional_edges(
            "sql_analyst",
            self._route_after_sql,
            {"python_sandbox": "python_sandbox", "synthesizer": "synthesizer"},
        )
        builder.add_edge("python_sandbox", "synthesizer")
        builder.add_edge("synthesizer", END)
        return builder.compile()

    def run(
        self,
        user_query: str,
        history: list[dict[str, Any]] | None = None,
        on_event: EventCallback | None = None,
    ) -> MultiAgentRunResult:
        """Execute the compiled LangGraph multi-agent workflow end-to-end."""
        started = time.perf_counter()
        self._event_cb = on_event
        try:
            initial_state: BizPulseGraphState = {
                "user_query": user_query,
                "history": history or [],
                "route_taken": [],
                "step_traces": [],
                "chart_paths": [],
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_tokens": 0,
            }
            final_state = self._graph.invoke(initial_state)
        finally:
            self._event_cb = None

        total_ms = round((time.perf_counter() - started) * 1000.0, 2)
        plan = AnalysisPlan.model_validate(final_state["plan"])
        steps = [AgentStepTrace.model_validate(s) for s in final_state.get("step_traces", [])]

        trace = AgentRunTrace(
            model=self.llm.model,
            user_query=user_query,
            final_answer=final_state.get("final_answer", ""),
            status=final_state.get("status", "completed"),
            steps=steps,
            total_prompt_tokens=final_state.get("total_prompt_tokens", 0),
            total_completion_tokens=final_state.get("total_completion_tokens", 0),
            total_tokens=final_state.get("total_tokens", 0),
            total_latency_ms=total_ms,
        )
        return MultiAgentRunResult(
            trace=trace,
            plan=plan,
            route_taken=final_state.get("route_taken", []),
            chart_paths=final_state.get("chart_paths", []),
            transport=self.executor.transport_name,
        )
