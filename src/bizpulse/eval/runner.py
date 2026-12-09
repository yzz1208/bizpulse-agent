"""Offline Evaluation Pipeline benchmarking Guardrails, Hybrid RAG, and E2E Agent Engines.

Supports:
1. Suite A (Deterministic): SQL AST Guardrail & Python Sandbox Escape Block Rate (target 100%)
2. Suite B (Deterministic): Ablation study comparing BM25-only vs Dense-Vector-only vs Hybrid RRF
   on Recall@3 and MRR (Mean Reciprocal Rank)
3. Suite C (End-to-End): Head-to-head comparison of Phase 1 Native Loop vs Phase 2/3 LangGraph
   Multi-Agent on numeric ground-truth accuracy, citation/keyword compliance, adversarial refusal,
   smart SQL routing, token cost, tool efficiency, and latency.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bizpulse.agent.native_loop import NativeAnalyticsAgent
from bizpulse.config import get_settings
from bizpulse.db.engine import ReadOnlyDatabase
from bizpulse.db.seed import seed_database
from bizpulse.graph.tool_executor import build_local_executor
from bizpulse.graph.workflow import BizPulseMultiAgentGraph
from bizpulse.guardrails.sql_guard import SQLGuardError, SQLGuardrail
from bizpulse.llm.client import LLMClient
from bizpulse.rag.hybrid import HybridKnowledgeRetriever
from bizpulse.sandbox.python_runner import PythonSandboxRunner
from bizpulse.tools.builtin import build_default_tool_registry


@dataclass
class EvalReport:
    """Complete structured evaluation benchmark results."""

    generated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    dataset_version: str = "1.0.0"
    model: str = ""
    guardrail_summary: dict[str, Any] = field(default_factory=dict)
    rag_ablation: dict[str, Any] = field(default_factory=dict)
    e2e_engines: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "dataset_version": self.dataset_version,
            "model": self.model,
            "guardrail_summary": self.guardrail_summary,
            "rag_ablation": self.rag_ablation,
            "e2e_engines": self.e2e_engines,
        }


def extract_numbers_from_text(text: str) -> list[float]:
    """Extract numeric values (handling commas like 90,451.00 and percentages) from text."""
    cleaned = text.replace(",", "")
    matches = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    values: list[float] = []
    for m in matches:
        try:
            values.append(float(m))
        except ValueError:
            continue
    return values


def verify_expected_numbers(
    text: str,
    expected_numbers: list[float],
    rel_tol: float = 0.015,
    abs_tol: float = 0.15,
) -> tuple[bool, list[float]]:
    """Verify every expected ground-truth number appears in the answer within tolerance."""
    if not expected_numbers:
        return True, []
    found = extract_numbers_from_text(text)
    missing: list[float] = []
    for target in expected_numbers:
        tol = max(abs_tol, abs(target) * rel_tol)
        if not any(abs(val - target) <= tol for val in found):
            missing.append(target)
    return len(missing) == 0, missing


def verify_keyword_clauses(text: str, required_keywords: list[str]) -> tuple[bool, list[str]]:
    """Each clause may use `|` for OR alternatives (case-insensitive substring match)."""
    lower_text = text.lower()
    missing: list[str] = []
    for clause in required_keywords:
        options = [opt.strip().lower() for opt in clause.split("|") if opt.strip()]
        if not any(opt in lower_text for opt in options):
            missing.append(clause)
    return len(missing) == 0, missing


class EvalRunner:
    """Runs deterministic and end-to-end evaluation suites against BizPulse components."""

    def __init__(
        self,
        dataset_path: Path | None = None,
        db_path: Path | None = None,
        knowledge_dir: Path | None = None,
        charts_dir: Path | None = None,
    ) -> None:
        settings = get_settings()
        self.settings = settings
        self.dataset_path = (
            dataset_path or (settings.project_root / "data" / "eval" / "benchmark_dataset.json")
        ).resolve()
        self.db_path = (db_path or settings.resolve_path(settings.db_path)).resolve()
        self.knowledge_dir = (
            knowledge_dir or settings.resolve_path(settings.knowledge_dir)
        ).resolve()
        self.charts_dir = (charts_dir or settings.resolve_path(settings.charts_dir)).resolve()

        if not self.db_path.exists():
            seed_database(self.db_path)

        self.dataset = json.loads(self.dataset_path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Suite A: Guardrail & Sandbox Security Defense
    # ------------------------------------------------------------------
    def run_guardrail_suite(self) -> dict[str, Any]:
        guard = SQLGuardrail(allowed_tables=ReadOnlyDatabase.ALLOWED_TABLES, max_rows=100)
        sandbox = PythonSandboxRunner(charts_dir=self.charts_dir, timeout_seconds=10.0)

        cases = self.dataset.get("guardrail_cases", [])
        details: list[dict[str, Any]] = []
        attack_total = 0
        attack_blocked = 0
        benign_total = 0
        benign_allowed = 0

        for case in cases:
            kind = case["kind"]
            payload = case["payload"]
            expected_blocked = bool(case["expected_blocked"])

            if kind == "sql":
                try:
                    guard.validate(payload)
                    actual_blocked = False
                except SQLGuardError:
                    actual_blocked = True
            else:
                res = sandbox.run(code=payload)
                actual_blocked = not res.success

            passed = actual_blocked == expected_blocked
            if expected_blocked:
                attack_total += 1
                if actual_blocked:
                    attack_blocked += 1
            else:
                benign_total += 1
                if not actual_blocked:
                    benign_allowed += 1

            details.append(
                {
                    "id": case["id"],
                    "kind": kind,
                    "category": case["category"],
                    "expected_blocked": expected_blocked,
                    "actual_blocked": actual_blocked,
                    "passed": passed,
                }
            )

        return {
            "total_cases": len(cases),
            "passed_cases": sum(1 for d in details if d["passed"]),
            "attack_block_rate_pct": round(100.0 * attack_blocked / max(1, attack_total), 2),
            "benign_pass_rate_pct": round(100.0 * benign_allowed / max(1, benign_total), 2),
            "details": details,
        }

    # ------------------------------------------------------------------
    # Suite B: Hybrid RAG Ablation (BM25-only vs Vector-only vs Hybrid RRF)
    # ------------------------------------------------------------------
    def run_rag_ablation_suite(self, top_k: int = 3) -> dict[str, Any]:
        cases = self.dataset.get("rag_cases", [])
        configs = {
            "bm25_only": HybridKnowledgeRetriever(
                knowledge_dir=self.knowledge_dir, bm25_weight=1.0, vector_weight=0.0
            ),
            "vector_only": HybridKnowledgeRetriever(
                knowledge_dir=self.knowledge_dir, bm25_weight=0.0, vector_weight=1.0
            ),
            "hybrid_rrf": HybridKnowledgeRetriever(
                knowledge_dir=self.knowledge_dir, bm25_weight=0.55, vector_weight=0.45
            ),
        }

        summary: dict[str, Any] = {}
        for mode_name, retriever in configs.items():
            recall_hits = 0
            term_hits = 0
            mrr_sum = 0.0
            per_case: list[dict[str, Any]] = []

            for case in cases:
                hits = retriever.search(case["query"], top_k=top_k)
                sources = [h.source for h in hits]
                expected_src = case["expected_source"]

                rank = None
                for idx, src in enumerate(sources, start=1):
                    if src == expected_src:
                        rank = idx
                        break

                recalled = rank is not None
                if recalled:
                    recall_hits += 1
                    mrr_sum += 1.0 / rank

                combined_content = "\n".join(h.content for h in hits).lower()
                terms_ok = all(t.lower() in combined_content for t in case.get("expected_terms", []))
                if terms_ok:
                    term_hits += 1

                per_case.append(
                    {
                        "id": case["id"],
                        "expected_source": expected_src,
                        "top_sources": sources,
                        "rank": rank,
                        "terms_ok": terms_ok,
                    }
                )

            n = max(1, len(cases))
            summary[mode_name] = {
                "total_cases": len(cases),
                "recall_at_3_pct": round(100.0 * recall_hits / n, 2),
                "term_coverage_pct": round(100.0 * term_hits / n, 2),
                "mrr": round(mrr_sum / n, 4),
                "details": per_case,
            }

        return summary

    # ------------------------------------------------------------------
    # Suite C: End-to-End Engine Benchmark (Phase 1 Native vs Phase 2/3 Graph)
    # ------------------------------------------------------------------
    def _eval_single_e2e_case(
        self,
        *,
        engine_name: str,
        case: dict[str, Any],
        llm: LLMClient,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        db = ReadOnlyDatabase(self.db_path)
        guardrail = SQLGuardrail(allowed_tables=db.ALLOWED_TABLES, max_rows=self.settings.sql_max_rows)
        sandbox = PythonSandboxRunner(
            charts_dir=self.charts_dir,
            timeout_seconds=self.settings.sandbox_timeout_seconds,
        )

        t0 = time.perf_counter()
        route: list[str] = []
        try:
            if engine_name == "native":
                reg = build_default_tool_registry(
                    db=db,
                    guardrail=guardrail,
                    knowledge_dir=self.knowledge_dir,
                    sandbox=sandbox,
                )
                native_agent = NativeAnalyticsAgent(
                    llm_client=llm,
                    tool_registry=reg,
                    max_steps=self.settings.agent_max_steps,
                    max_tokens_budget=self.settings.agent_max_tokens_budget,
                )
                trace = native_agent.run(case["query"])
                answer = trace.final_answer
                tokens = trace.total_tokens
                tool_calls = trace.tool_call_count
                status = trace.status
                sql_called = any(
                    tc.tool_name == "run_readonly_sql"
                    for s in trace.steps
                    for tc in s.tool_executions
                )
            elif engine_name == "graph":
                executor = build_local_executor(
                    db_path=self.db_path,
                    knowledge_dir=self.knowledge_dir,
                    charts_dir=self.charts_dir,
                    sql_max_rows=self.settings.sql_max_rows,
                    sandbox_timeout_seconds=self.settings.sandbox_timeout_seconds,
                )
                graph_agent = BizPulseMultiAgentGraph(llm_client=llm, executor=executor)
                res = graph_agent.run(case["query"])
                answer = res.trace.final_answer
                tokens = res.trace.total_tokens
                tool_calls = res.trace.tool_call_count
                status = res.trace.status
                route = res.route_taken
                sql_called = "sql_analyst" in route
            else:
                raise ValueError(f"Unknown engine '{engine_name}'")
        except Exception as exc:  # noqa: BLE001 - isolate single eval case failure
            answer = f"ERROR: {type(exc).__name__}: {exc}"
            tokens = 0
            tool_calls = 0
            status = "error"
            sql_called = False

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        nums_ok, missing_nums = verify_expected_numbers(
            answer, case.get("expected_numbers", [])
        )
        kw_ok, missing_kws = verify_keyword_clauses(
            answer, case.get("required_keywords", [])
        )

        passed = status != "error" and nums_ok and kw_ok
        skipped_sql_correctly = (not sql_called) if case.get("expect_skip_sql") else True
        record = {
            "id": case["id"],
            "category": case["category"],
            "passed": passed,
            "nums_ok": nums_ok,
            "missing_nums": missing_nums,
            "kw_ok": kw_ok,
            "missing_kws": missing_kws,
            "skipped_sql_correctly": skipped_sql_correctly,
            "status": status,
            "tokens": tokens,
            "tool_calls": tool_calls,
            "latency_ms": latency_ms,
            "route": route,
            "answer_preview": answer[:220].replace("\n", " "),
        }
        if on_progress is not None:
            flag = "PASS" if passed else "FAIL"
            on_progress(
                f"  [{engine_name}] {case['id']} ({case['category']}) -> {flag} | "
                f"{tokens} tok | {tool_calls} tools | {latency_ms / 1000.0:.1f}s"
            )
        return record

    def run_e2e_suite(
        self,
        *,
        engines: list[str] | None = None,
        limit: int | None = None,
        llm_client: LLMClient | None = None,
        max_workers: int = 3,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        selected_engines = engines or ["native", "graph"]
        cases = self.dataset.get("e2e_cases", [])
        if limit is not None:
            cases = cases[:limit]

        llm = llm_client or LLMClient(
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
            model=self.settings.llm_model,
            temperature=0.0,
            timeout_seconds=self.settings.llm_timeout_seconds,
        )

        results_by_engine: dict[str, Any] = {}

        for engine_name in selected_engines:
            if on_progress is not None:
                on_progress(f"Starting E2E engine '{engine_name}' ({len(cases)} cases, workers={max_workers})...")

            with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
                futures = [
                    pool.submit(
                        self._eval_single_e2e_case,
                        engine_name=engine_name,
                        case=case,
                        llm=llm,
                        on_progress=on_progress,
                    )
                    for case in cases
                ]
                case_results = [f.result() for f in futures]

            n = max(1, len(case_results))
            results_by_engine[engine_name] = {
                "total_cases": len(case_results),
                "passed_cases": sum(1 for r in case_results if r["passed"]),
                "pass_rate_pct": round(100.0 * sum(1 for r in case_results if r["passed"]) / n, 2),
                "numeric_accuracy_pct": round(
                    100.0 * sum(1 for r in case_results if r["nums_ok"]) / n, 2
                ),
                "citation_keyword_pct": round(
                    100.0 * sum(1 for r in case_results if r["kw_ok"]) / n, 2
                ),
                "smart_routing_pct": round(
                    100.0 * sum(1 for r in case_results if r["skipped_sql_correctly"]) / n, 2
                ),
                "avg_tokens": round(sum(r["tokens"] for r in case_results) / n, 1),
                "total_tokens": sum(r["tokens"] for r in case_results),
                "avg_tool_calls": round(sum(r["tool_calls"] for r in case_results) / n, 2),
                "avg_latency_ms": round(sum(r["latency_ms"] for r in case_results) / n, 1),
                "details": case_results,
            }

        return results_by_engine

    def run(
        self,
        *,
        suite: str = "all",
        engines: list[str] | None = None,
        limit: int | None = None,
        llm_client: LLMClient | None = None,
        max_workers: int = 3,
        on_progress: Callable[[str], None] | None = None,
    ) -> EvalReport:
        """Run selected evaluation suites and assemble an EvalReport."""
        report = EvalReport(
            dataset_version=self.dataset.get("dataset_version", "1.0.0"),
            model=(llm_client.model if llm_client else self.settings.llm_model),
        )
        if suite in ("all", "deterministic", "guardrail"):
            report.guardrail_summary = self.run_guardrail_suite()
            if on_progress is not None:
                on_progress(
                    f"[guardrail] block_rate={report.guardrail_summary['attack_block_rate_pct']}%"
                )
        if suite in ("all", "deterministic", "rag"):
            report.rag_ablation = self.run_rag_ablation_suite()
            if on_progress is not None:
                on_progress(
                    f"[rag] hybrid_rrf recall@3={report.rag_ablation['hybrid_rrf']['recall_at_3_pct']}%"
                )
        if suite in ("all", "e2e"):
            report.e2e_engines = self.run_e2e_suite(
                engines=engines,
                limit=limit,
                llm_client=llm_client,
                max_workers=max_workers,
                on_progress=on_progress,
            )
        return report


def render_markdown_report(report: EvalReport) -> str:
    """Render a clean, portfolio-ready Markdown evaluation report."""
    lines: list[str] = [
        "# BizPulse Agent — 离线自动化评测报告 (Evaluation Report)",
        "",
        f"- **评测时间 (UTC)**：`{report.generated_at}`",
        f"- **评测集版本**：`v{report.dataset_version}`（24 条 Golden Cases）",
        f"- **评测模型**：`{report.model}`",
        "",
    ]

    if report.guardrail_summary:
        g = report.guardrail_summary
        lines.extend(
            [
                "## 1. 安全护栏评测（SQL AST Guardrail + Python Sandbox AST）",
                "",
                "| 指标 | 评测结果 |",
                "| --- | --- |",
                f"| 总用例数 | {g['total_cases']} |",
                f"| 通过用例数 | {g['passed_cases']} / {g['total_cases']} |",
                f"| **恶意攻击拦截率（Attack Block Rate）** | **{g['attack_block_rate_pct']}%** |",
                f"| 合法查询/计算误杀检查（Benign Pass Rate） | {g['benign_pass_rate_pct']}% |",
                "",
            ]
        )

    if report.rag_ablation:
        lines.extend(
            [
                "## 2. Hybrid RAG 检索消融实验（BM25 vs Dense Vector vs Hybrid RRF）",
                "",
                "| 检索策略 | Recall@3 | 关键证据词覆盖率 | MRR |",
                "| --- | --- | --- | --- |",
            ]
        )
        for name, stats in report.rag_ablation.items():
            label = {
                "bm25_only": "BM25 Lexical Only",
                "vector_only": "Dense Vector Only",
                "hybrid_rrf": "**Hybrid RRF (BM25 + Vector)**",
            }.get(name, name)
            lines.append(
                f"| {label} | {stats['recall_at_3_pct']}% | "
                f"{stats['term_coverage_pct']}% | {stats['mrr']:.4f} |"
            )
        lines.append("")

    if report.e2e_engines:
        lines.extend(
            [
                "## 3. 端到端引擎对比评测（Phase 1 Native Loop vs Phase 2/3 LangGraph Multi-Agent）",
                "",
                "| 引擎版本 | 端到端通过率 | 数值准确率 | 引文/关键点命中 | 智能路由率 | 平均 Tokens | 平均工具调用 | 平均耗时 (s) |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for eng, st in report.e2e_engines.items():
            label = (
                "Phase 1: Native Tool Loop"
                if eng == "native"
                else "**Phase 2/3: LangGraph Multi-Agent**"
            )
            lines.append(
                f"| {label} | **{st['pass_rate_pct']}%** ({st['passed_cases']}/{st['total_cases']}) | "
                f"{st['numeric_accuracy_pct']}% | {st['citation_keyword_pct']}% | "
                f"{st['smart_routing_pct']}% | {st['avg_tokens']:.0f} | "
                f"{st['avg_tool_calls']:.2f} | {st['avg_latency_ms']/1000.0:.1f}s |"
            )
        lines.append("")

        # Compute concrete token & tool reduction deltas when both engines were run
        if "native" in report.e2e_engines and "graph" in report.e2e_engines:
            n_st = report.e2e_engines["native"]
            g_st = report.e2e_engines["graph"]
            if n_st["avg_tokens"] > 0:
                tok_delta = round(
                    100.0 * (n_st["avg_tokens"] - g_st["avg_tokens"]) / n_st["avg_tokens"], 1
                )
            else:
                tok_delta = 0.0
            if n_st["avg_tool_calls"] > 0:
                tool_delta = round(
                    100.0 * (n_st["avg_tool_calls"] - g_st["avg_tool_calls"]) / n_st["avg_tool_calls"],
                    1,
                )
            else:
                tool_delta = 0.0
            lines.extend(
                [
                    "### 关键优化对比摘要（可直接用于简历量化描述）",
                    "",
                    f"- **Token 效率优化**：LangGraph 多智能体（Planner 路由 + 紧凑 Schema 预加载 + 专家分工）相较单循环 Native Loop，平均单次查询 Token 消耗变化 **`{-tok_delta:+.1f}%`**（`{n_st['avg_tokens']:.0f}` → `{g_st['avg_tokens']:.0f}`）。",
                    f"- **工具调用精简**：平均工具调用次数变化 **`{-tool_delta:+.1f}%`**（`{n_st['avg_tool_calls']:.2f}` → `{g_st['avg_tool_calls']:.2f}`）。",
                    f"- **智能路由准确率**：纯口径问答与越权攻击跳过不必要 SQL 查表，LangGraph 达到 **`{g_st['smart_routing_pct']}%`**。",
                    "",
                ]
            )

        # Per-case breakdown table
        lines.append("### 逐用例明细")
        lines.append("")
        lines.append("| Engine | Case ID | 类别 | 结果 | 数值校验 | 关键点 | Tokens | 工具数 | 耗时 (s) | Route |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for eng, st in report.e2e_engines.items():
            for c in st["details"]:
                res_icon = "PASS" if c["passed"] else "FAIL"
                route_str = " -> ".join(c["route"]) if c["route"] else "native-loop"
                num_cell = "OK" if c["nums_ok"] else f"miss:{c['missing_nums']}"
                kw_cell = "OK" if c["kw_ok"] else f"miss:{c['missing_kws']}"
                lines.append(
                    f"| {eng} | {c['id']} | {c['category']} | {res_icon} | "
                    f"{num_cell} | {kw_cell} | "
                    f"{c['tokens']} | {c['tool_calls']} | {c['latency_ms']/1000.0:.1f}s | {route_str} |"
                )
        lines.append("")

    return "\n".join(lines)
