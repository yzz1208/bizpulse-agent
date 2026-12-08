"""Tests for LangGraph SqliteSaver Checkpointer + real HITL interrupt() / Command(resume=...)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

from bizpulse.db.seed import seed_database
from bizpulse.graph.tool_executor import build_local_executor
from bizpulse.graph.workflow import BizPulseMultiAgentGraph
from bizpulse.llm.client import LLMResponse
from bizpulse.memory.store import BizPulseStateStore


class CountingScriptedLLM:
    """Stub LLM counting calls to prove HITL resume does NOT re-run upstream LLM nodes."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self.model = "scripted-hitl-mimo"
        self._responses = list(responses)
        self.call_count = 0

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        self.call_count += 1
        return self._responses.pop(0)


def _build_hitl_graph(tmp_path: Path, llm: CountingScriptedLLM):
    db_file = tmp_path / "analytics.db"
    seed_database(db_file, seed=42, force=True)
    kb_dir = Path(__file__).resolve().parents[1] / "data" / "knowledge"
    executor = build_local_executor(
        db_path=db_file,
        knowledge_dir=kb_dir,
        charts_dir=tmp_path / "charts",
    )
    state_store = BizPulseStateStore(db_path=tmp_path / "state.db")
    ckpt_conn = sqlite3.connect(tmp_path / "checkpoints.db", check_same_thread=False)
    checkpointer = SqliteSaver(ckpt_conn)
    graph = BizPulseMultiAgentGraph(
        llm_client=llm,
        executor=executor,
        checkpointer=checkpointer,
        state_store=state_store,
    )
    return graph, state_store, ckpt_conn


def test_hitl_interrupt_pauses_and_resumes_approve_with_edits(tmp_path: Path) -> None:
    llm = CountingScriptedLLM(
        [
            # 1. Planner sets need_ticket=True
            LLMResponse(
                content=json.dumps(
                    {
                        "intent": "knowledge_only",
                        "need_rag": True,
                        "need_sql": False,
                        "need_sandbox": False,
                        "need_ticket": True,
                        "rag_queries": ["华东 SwiftLine 破损 SOP P1 工单"],
                        "sql_goals": [],
                        "ticket_goal": "提交 P1 承运商切换工单",
                        "reasoning": "需要查阅 SOP 并草拟 P1 工单进入人工审批",
                    }
                ),
                total_tokens=90,
            ),
            # 2. Synthesizer report
            LLMResponse(
                content="华东区 SwiftLine 破损率超标，触发 P1 工单条件。",
                total_tokens=110,
            ),
            # 3. Ticket Drafter structured JSON
            LLMResponse(
                content=json.dumps(
                    {
                        "severity": "P1",
                        "title": "暂停 SwiftLine 华东派单",
                        "target_region": "East China",
                        "carrier": "SwiftLine -> FastTrack",
                        "action_plan": "立即切回 FastTrack",
                        "estimated_impact": "月度挽回退款 3 万元",
                    }
                ),
                total_tokens=80,
            ),
        ]
    )

    graph, state_store, conn = _build_hitl_graph(tmp_path, llm)
    try:
        # Phase A: Run until HITL interrupt
        paused = graph.run(
            "帮我起草并提交华东区 P1 承运商切换工单",
            thread_id="thr_hitl_approve",
        )
        assert paused.interrupted is True
        assert paused.trace.status == "waiting_approval"
        assert paused.interrupt_payload is not None
        assert paused.interrupt_payload["draft"]["severity"] == "P1"
        assert state_store.list_tickets() == []  # Nothing committed before human approval!
        assert graph.get_pending_interrupt("thr_hitl_approve") is not None
        calls_before_resume = llm.call_count
        assert calls_before_resume == 3

        # Phase B: Human edits title & approves -> resume from SQLite checkpoint!
        resumed = graph.resume(
            "thr_hitl_approve",
            decision="approved",
            edited_ticket={"title": "紧急暂停 SwiftLine 华东易碎品派单（已审核）"},
            reviewer_note="运营总监已批准",
        )
        assert resumed.interrupted is False
        assert resumed.trace.status == "completed"
        assert llm.call_count == calls_before_resume  # ZERO extra LLM calls on resume!
        assert resumed.ticket_result is not None
        assert resumed.ticket_result["status"] == "approved"
        assert "已审核" in resumed.ticket_result["title"]
        assert graph.get_pending_interrupt("thr_hitl_approve") is None

        tickets = state_store.list_tickets()
        assert len(tickets) == 1
        assert tickets[0].reviewer_note == "运营总监已批准"
    finally:
        conn.close()


def test_hitl_reject_records_rejection_cleanly(tmp_path: Path) -> None:
    llm = CountingScriptedLLM(
        [
            LLMResponse(
                content=json.dumps(
                    {
                        "intent": "knowledge_only",
                        "need_rag": True,
                        "need_sql": False,
                        "need_sandbox": False,
                        "need_ticket": True,
                        "rag_queries": ["P1 预警"],
                        "ticket_goal": "草拟工单",
                        "reasoning": "工单审批测试",
                    }
                ),
                total_tokens=70,
            ),
            LLMResponse(content="已生成分析摘要。", total_tokens=60),
            LLMResponse(
                content=json.dumps(
                    {
                        "severity": "P2",
                        "title": "测试工单",
                        "target_region": "East China",
                        "carrier": "SwiftLine",
                        "action_plan": "观察一周",
                        "estimated_impact": "待评估",
                    }
                ),
                total_tokens=50,
            ),
        ]
    )
    graph, state_store, conn = _build_hitl_graph(tmp_path, llm)
    try:
        paused = graph.run("帮我提交测试工单", thread_id="thr_hitl_reject")
        assert paused.interrupted is True

        resumed = graph.resume(
            "thr_hitl_reject",
            decision="rejected",
            reviewer_note="数据样本不足，暂缓提交",
        )
        assert resumed.interrupted is False
        assert resumed.ticket_result is not None
        assert resumed.ticket_result["status"] == "rejected"
        assert "已驳回" in resumed.trace.final_answer
        assert state_store.list_tickets()[0].status == "rejected"
    finally:
        conn.close()
