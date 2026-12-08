"""Unit tests for NativeAnalyticsAgent loop: tool use, reflection retry, truncation, budget guard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bizpulse.agent.native_loop import NativeAnalyticsAgent
from bizpulse.db.engine import ReadOnlyDatabase
from bizpulse.db.seed import seed_database
from bizpulse.guardrails.sql_guard import SQLGuardrail
from bizpulse.llm.client import LLMResponse, ToolCallRequest
from bizpulse.tools.builtin import build_default_tool_registry


class FakeLLMClient:
    """Deterministic stub LLM returning scripted turns."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self.model = "fake-mimo-model"
        self._responses = list(responses)
        self.seen_messages: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        self.seen_messages.append([dict(m) for m in messages])
        return self._responses.pop(0)


def _make_registry(tmp_path: Path):
    db_file = tmp_path / "agent_test.db"
    seed_database(db_file, seed=42, force=True)
    db = ReadOnlyDatabase(db_file)
    guard = SQLGuardrail(allowed_tables=db.ALLOWED_TABLES, max_rows=20)
    kb_dir = Path(__file__).resolve().parents[1] / "data" / "knowledge"
    return build_default_tool_registry(db=db, guardrail=guard, knowledge_dir=kb_dir)


def test_agent_reflection_recovers_from_guardrail_error(tmp_path: Path) -> None:
    registry = _make_registry(tmp_path)
    fake_llm = FakeLLMClient(
        [
            # Turn 1: tries unsafe SQL -> blocked by SQLGuardrail
            LLMResponse(
                content="Checking orders...",
                tool_calls=[
                    ToolCallRequest(
                        id="call_1",
                        name="run_readonly_sql",
                        arguments_json=json.dumps({"sql": "DROP TABLE orders"}),
                    )
                ],
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
            ),
            # Turn 2: self-corrects to valid SELECT query
            LLMResponse(
                content="Retrying with valid SELECT...",
                tool_calls=[
                    ToolCallRequest(
                        id="call_2",
                        name="run_readonly_sql",
                        arguments_json=json.dumps({"sql": "SELECT COUNT(*) AS cnt FROM orders"}),
                    )
                ],
                prompt_tokens=150,
                completion_tokens=25,
                total_tokens=175,
            ),
            # Turn 3: final answer
            LLMResponse(
                content="总订单数为 2800 笔。",
                tool_calls=[],
                prompt_tokens=200,
                completion_tokens=15,
                total_tokens=215,
            ),
        ]
    )

    agent = NativeAnalyticsAgent(llm_client=fake_llm, tool_registry=registry, max_steps=5)
    trace = agent.run("统计订单总数")

    assert trace.status == "completed"
    assert trace.final_answer == "总订单数为 2800 笔。"
    assert len(trace.steps) == 3
    assert trace.steps[0].tool_executions[0].success is False
    assert "SQLGuardError" in (trace.steps[0].tool_executions[0].error or "")
    assert trace.steps[1].tool_executions[0].success is True
    assert trace.total_tokens == 510


def test_agent_token_budget_guard_triggers_graceful_summary(tmp_path: Path) -> None:
    registry = _make_registry(tmp_path)
    fake_llm = FakeLLMClient(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(id="call_1", name="list_tables", arguments_json="{}"),
                ],
                prompt_tokens=400,
                completion_tokens=200,
                total_tokens=600,
            ),
            # Graceful finalization turn (tools=None)
            LLMResponse(
                content="已达预算上限，当前已确认共有 6 张业务表。",
                tool_calls=[],
                prompt_tokens=500,
                completion_tokens=30,
                total_tokens=530,
            ),
        ]
    )

    agent = NativeAnalyticsAgent(
        llm_client=fake_llm,
        tool_registry=registry,
        max_steps=5,
        max_tokens_budget=500,
    )
    trace = agent.run("做全量深度分析")

    assert trace.status == "budget_exceeded"
    assert "6 张业务表" in trace.final_answer
    assert trace.tool_call_count == 1
