"""FastAPI SSE streaming, HITL resume, memory CRUD, and security tests."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from langgraph.checkpoint.sqlite import SqliteSaver

from bizpulse.api.app import create_app
from bizpulse.db.seed import seed_database
from bizpulse.graph.tool_executor import build_local_executor
from bizpulse.graph.workflow import BizPulseMultiAgentGraph
from bizpulse.llm.client import LLMResponse
from bizpulse.memory.store import BizPulseStateStore


class StubLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self.model = "stub-mimo-sse"
        self._responses = list(responses)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        return self._responses.pop(0)


def _parse_sse_events(body_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for frame in body_text.strip().split("\n\n"):
        ev_type = "message"
        data_raw = ""
        for line in frame.splitlines():
            if line.startswith("event:"):
                ev_type = line[6:].strip()
            elif line.startswith("data:"):
                data_raw += line[5:].strip()
        if data_raw:
            events.append((ev_type, json.loads(data_raw)))
    return events


def test_fastapi_sse_hitl_memory_and_chart_security(tmp_path: Path) -> None:
    db_file = tmp_path / "analytics.db"
    charts_dir = tmp_path / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    seed_database(db_file, seed=42, force=True)

    kb_dir = Path(__file__).resolve().parents[1] / "data" / "knowledge"
    executor = build_local_executor(
        db_path=db_file,
        knowledge_dir=kb_dir,
        charts_dir=charts_dir,
    )
    store = BizPulseStateStore(db_path=tmp_path / "state.db")
    conn = sqlite3.connect(tmp_path / "ckpt.db", check_same_thread=False)

    llm = StubLLM(
        [
            LLMResponse(
                content=json.dumps(
                    {
                        "intent": "knowledge_only",
                        "need_rag": True,
                        "need_sql": False,
                        "need_sandbox": False,
                        "need_ticket": True,
                        "rag_queries": ["P1 预警红线"],
                        "ticket_goal": "发起 P1 审批工单",
                        "reasoning": "需要检索口径并进入 HITL 审批",
                    }
                ),
                total_tokens=100,
            ),
            LLMResponse(content="依据 metrics_glossary.md，退货率 >= 12% 触发 P1。", total_tokens=120),
            LLMResponse(
                content=json.dumps(
                    {
                        "severity": "P1",
                        "title": "华东区退货异常 P1 工单",
                        "target_region": "East China",
                        "carrier": "SwiftLine -> FastTrack",
                        "action_plan": "暂停 SwiftLine 并切换至 FastTrack",
                        "estimated_impact": "挽回退款损失",
                    }
                ),
                total_tokens=90,
            ),
        ]
    )
    graph = BizPulseMultiAgentGraph(
        llm_client=llm,
        executor=executor,
        checkpointer=SqliteSaver(conn),
        state_store=store,
    )
    app = create_app(graph=graph, state_store=store, charts_dir=charts_dir)

    try:
        with TestClient(app) as client:
            # 1. Workbench HTML & Health
            assert client.get("/").status_code == 200
            health = client.get("/api/health").json()
            assert health["status"] == "ok"
            assert health["hitl_enabled"] is True

            # 2. Memory CRUD
            m_create = client.post(
                "/api/memories",
                json={"content": "默认使用净 GMV 统计营收", "category": "preference"},
            )
            assert m_create.status_code == 200
            mem_id = m_create.json()["memory"]["memory_id"]
            assert len(client.get("/api/memories").json()["memories"]) == 1

            # 3. SSE Stream chat -> triggers HITL interrupt
            stream_res = client.post(
                "/api/chat/stream",
                json={
                    "thread_id": "thr_api_01",
                    "query": "请记住：我是华东供应链负责人。帮我查 P1 红线并提交工单。",
                },
            )
            assert stream_res.status_code == 200
            events = _parse_sse_events(stream_res.text)
            event_names = [e[0] for e in events]
            assert "run_start" in event_names
            assert "final_answer" in event_names
            assert "hitl_interrupt" in event_names
            assert "trace_summary" in event_names
            assert "done" in event_names

            # Auto-captured memory + pending interrupt visible on thread restore!
            thread_state = client.get("/api/threads/thr_api_01").json()
            assert thread_state["pending_interrupt"] is not None
            assert len(client.get("/api/memories").json()["memories"]) >= 2

            # 4. Resume HITL approval over SSE
            resume_res = client.post(
                "/api/chat/resume",
                json={
                    "thread_id": "thr_api_01",
                    "decision": "approved",
                    "reviewer_note": "批准切换",
                },
            )
            assert resume_res.status_code == 200
            resume_events = _parse_sse_events(resume_res.text)
            assert any(name == "ticket_resolved" for name, _ in resume_events)
            assert len(client.get("/api/tickets").json()["tickets"]) == 1
            assert len(client.get("/api/traces").json()["traces"]) >= 1

            # 5. Chart endpoint rejects path traversal / non-png
            assert client.get("/api/charts/..secret.png").status_code == 400
            assert client.get("/api/charts/not_a_png.txt").status_code == 400
            assert client.get("/api/charts/missing.png").status_code == 404

            # Cleanup memory delete
            assert client.delete(f"/api/memories/{mem_id}").status_code == 200
    finally:
        conn.close()
