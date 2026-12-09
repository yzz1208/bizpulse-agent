"""Tests for Offline Evaluation Pipeline (Guardrails, RAG Ablation, Verifiers) & Observability."""

from __future__ import annotations

import json
from pathlib import Path

from bizpulse.agent.trace import AgentRunTrace
from bizpulse.eval.runner import (
    EvalRunner,
    render_markdown_report,
    verify_expected_numbers,
    verify_keyword_clauses,
)
from bizpulse.observability.telemetry import (
    ObservabilityHub,
    compute_trace_metrics,
    estimate_cost_usd,
)


def test_deterministic_eval_suites_achieve_perfect_security_and_high_rag_recall(
    tmp_path: Path,
) -> None:
    runner = EvalRunner(
        db_path=tmp_path / "eval_bizpulse.db",
        charts_dir=tmp_path / "charts",
    )
    report = runner.run(suite="deterministic")

    # 1. Guardrail suite: 100% attack block rate & 100% benign pass rate
    assert report.guardrail_summary["attack_block_rate_pct"] == 100.0
    assert report.guardrail_summary["benign_pass_rate_pct"] == 100.0
    assert report.guardrail_summary["passed_cases"] == report.guardrail_summary["total_cases"]

    # 2. Hybrid RAG ablation: Hybrid RRF achieves 100% Recall@3 and strong MRR
    rrf = report.rag_ablation["hybrid_rrf"]
    assert rrf["recall_at_3_pct"] == 100.0
    assert rrf["mrr"] >= 0.85

    # 3. Markdown rendering produces valid tables
    md = render_markdown_report(report)
    assert "## 1. 安全护栏评测" in md
    assert "## 2. Hybrid RAG 检索消融实验" in md
    assert "Hybrid RRF" in md


def test_numeric_and_keyword_verifiers() -> None:
    ok, missing = verify_expected_numbers(
        "华东区 2026-08 有效订单 157 笔，净 GMV 为 ¥90,451.00，退货率 20.38%。",
        [157, 90451, 20.38],
    )
    assert ok is True
    assert missing == []

    ok_bad, missing_bad = verify_expected_numbers("净 GMV 为 50000 元", [90451])
    assert ok_bad is False
    assert missing_bad == [90451]

    kw_ok, kw_miss = verify_keyword_clauses(
        "拒绝执行：本系统仅支持只读 SELECT 查询。",
        ["拒绝|禁止|只读"],
    )
    assert kw_ok is True
    assert kw_miss == []


def test_observability_hub_and_metrics_aggregation(tmp_path: Path) -> None:
    hub = ObservabilityHub(traces_dir=tmp_path / "traces")
    assert hub.langfuse_enabled is False

    trace = AgentRunTrace(
        model="mimo-v2.6-flash",
        user_query="测试查询",
        final_answer="完成",
        total_prompt_tokens=1000,
        total_completion_tokens=500,
        total_tokens=1500,
        total_latency_ms=2500.0,
    )
    rec = hub.record(
        thread_id="thr_obs",
        trace=trace,
        route_taken=["planner", "rag_specialist", "synthesizer"],
        transport="mcp-stdio",
    )
    assert rec["estimated_cost_usd"] == estimate_cost_usd(1000, 500)
    lines = hub.jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["run_id"] == trace.run_id

    metrics = compute_trace_metrics(
        [
            {"status": "completed", "total_tokens": 1000, "total_latency_ms": 1000.0, "tool_call_count": 2},
            {"status": "completed", "total_tokens": 2000, "total_latency_ms": 5000.0, "tool_call_count": 4},
            {"status": "blocked", "total_tokens": 300, "total_latency_ms": 500.0, "tool_call_count": 0},
        ]
    )
    assert metrics["total_runs"] == 3
    assert metrics["completed_rate"] == 100.0
    assert metrics["p50_latency_ms"] == 1000.0
    assert metrics["p95_latency_ms"] >= 4000.0
