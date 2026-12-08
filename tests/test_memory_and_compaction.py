"""Tests for Dual-Layer Memory, Rolling Context Compaction, Tickets & Trace Store."""

from pathlib import Path

from bizpulse.agent.trace import AgentRunTrace
from bizpulse.memory.store import BizPulseStateStore


def test_rolling_context_compaction_triggers_and_bounds_window(tmp_path: Path) -> None:
    store = BizPulseStateStore(
        db_path=tmp_path / "state.db",
        max_recent_turns=4,
        compact_trigger_turns=6,
    )
    tid = "thr_compact_01"
    for i in range(1, 6):
        store.append_turn(tid, "user", f"问题 {i}：华东区月度数据查询")
    # 5 turns < trigger (6) -> not compacted yet
    assert store.compact_thread_if_needed(tid) is False

    store.append_turn(tid, "assistant", "回答 5：退货率 21.66%")
    assert store.compact_thread_if_needed(tid) is True

    ctx = store.build_session_context(tid)
    assert ctx.total_turns_in_thread == 6
    assert len(ctx.recent_turns) == 4
    assert "问题 1" in ctx.rolling_summary
    assert "历史对话压缩摘要" in ctx.format_prompt_block()


def test_long_term_memory_crud_and_auto_preference_extraction(tmp_path: Path) -> None:
    store = BizPulseStateStore(db_path=tmp_path / "state.db")

    captured = store.extract_and_store_preferences(
        "thr_pref",
        "请记住：我负责华东区供应链运营，以后默认按 Net GMV 汇报。",
    )
    assert len(captured) >= 1
    assert any("华东区供应链运营" in m.content for m in store.list_memories())

    # Manual add + deduplication + delete
    m1 = store.add_memory("图表标题统一使用中文")
    m2 = store.add_memory("图表标题统一使用中文")
    assert m1.memory_id == m2.memory_id
    assert store.delete_memory(m1.memory_id) is True
    assert store.delete_memory(m1.memory_id) is False


def test_ticket_and_trace_persistence(tmp_path: Path) -> None:
    store = BizPulseStateStore(db_path=tmp_path / "state.db")
    tk = store.save_ticket(
        thread_id="thr_t1",
        severity="P1",
        title="暂停 SwiftLine 华东易碎品派单",
        target_region="East China",
        carrier="SwiftLine -> FastTrack",
        action_plan="切回 FastTrack 并追偿破损退款",
        estimated_impact="月度挽回退款 26,000+ 元",
        status="approved",
        reviewer_note="同意立即执行",
    )
    tickets = store.list_tickets()
    assert len(tickets) == 1
    assert tickets[0].ticket_id == tk.ticket_id
    assert tickets[0].status == "approved"

    trace = AgentRunTrace(
        model="mimo-v2.6-flash",
        user_query="华东退货率分析",
        final_answer="结论",
        total_tokens=1234,
        total_latency_ms=4567.8,
    )
    store.save_run_trace(
        thread_id="thr_t1",
        trace=trace,
        route_taken=["planner", "rag_specialist", "sql_analyst", "synthesizer"],
        chart_paths=[],
        transport="mcp-stdio",
    )
    traces = store.list_traces()
    assert len(traces) == 1
    assert traces[0]["run_id"] == trace.run_id
    assert traces[0]["transport"] == "mcp-stdio"
