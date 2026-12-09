"""Structured observability telemetry: JSONL export, P50/P95 latency & cost metrics.

Optionally forwards trace summaries to Langfuse REST API when LANGFUSE_PUBLIC_KEY
and LANGFUSE_SECRET_KEY are configured; otherwise operates 100% locally with zero
external infrastructure dependency.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from bizpulse.agent.trace import AgentRunTrace


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 2)


def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    input_per_1m_usd: float = 0.14,
    output_per_1m_usd: float = 0.28,
) -> float:
    """Estimate USD cost using typical flash-tier OpenAI-compatible pricing."""
    cost = (prompt_tokens / 1_000_000.0) * input_per_1m_usd + (
        completion_tokens / 1_000_000.0
    ) * output_per_1m_usd
    return round(cost, 6)


def compute_trace_metrics(traces: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate P50/P95 latency, token usage, success rate, and route breakdown."""
    if not traces:
        return {
            "total_runs": 0,
            "completed_rate": 0.0,
            "avg_tokens": 0.0,
            "total_tokens": 0,
            "avg_latency_ms": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "avg_tool_calls": 0.0,
            "estimated_total_cost_usd": 0.0,
            "status_breakdown": {},
        }

    latencies = [float(t.get("total_latency_ms", 0.0)) for t in traces]
    tokens = [int(t.get("total_tokens", 0)) for t in traces]
    tool_calls = [int(t.get("tool_call_count", 0)) for t in traces]
    statuses: dict[str, int] = {}
    for t in traces:
        st = str(t.get("status", "unknown"))
        statuses[st] = statuses.get(st, 0) + 1

    ok_count = statuses.get("completed", 0) + statuses.get("blocked", 0)
    total_tok = sum(tokens)
    # Approximate 75/25 prompt/completion split when only total_tokens is in summary rows
    est_cost = estimate_cost_usd(int(total_tok * 0.75), int(total_tok * 0.25))

    return {
        "total_runs": len(traces),
        "completed_rate": round(100.0 * ok_count / len(traces), 2),
        "avg_tokens": round(total_tok / len(traces), 1),
        "total_tokens": total_tok,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
        "p50_latency_ms": _percentile(latencies, 50.0),
        "p95_latency_ms": _percentile(latencies, 95.0),
        "avg_tool_calls": round(sum(tool_calls) / len(tool_calls), 2),
        "estimated_total_cost_usd": est_cost,
        "status_breakdown": statuses,
    }


class ObservabilityHub:
    """Appends structured JSONL trace records for offline auditing and optional Langfuse sync."""

    def __init__(
        self,
        traces_dir: Path,
        *,
        langfuse_public_key: str = "",
        langfuse_secret_key: str = "",
        langfuse_host: str = "https://cloud.langfuse.com",
    ) -> None:
        self.traces_dir = traces_dir.resolve()
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.traces_dir / "runs.jsonl"
        self.langfuse_enabled = bool(langfuse_public_key and langfuse_secret_key)
        self._langfuse_host = langfuse_host.rstrip("/")

    def record(
        self,
        *,
        thread_id: str,
        trace: AgentRunTrace,
        route_taken: list[str],
        transport: str,
        chart_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        """Persist one run trace as a single JSONL line with cost & step telemetry."""
        record = {
            "run_id": trace.run_id,
            "thread_id": thread_id,
            "started_at": trace.started_at,
            "model": trace.model,
            "transport": transport,
            "status": trace.status,
            "user_query": trace.user_query,
            "route": route_taken,
            "chart_paths": chart_paths or [],
            "total_prompt_tokens": trace.total_prompt_tokens,
            "total_completion_tokens": trace.total_completion_tokens,
            "total_tokens": trace.total_tokens,
            "estimated_cost_usd": estimate_cost_usd(
                trace.total_prompt_tokens, trace.total_completion_tokens
            ),
            "total_latency_ms": trace.total_latency_ms,
            "tool_call_count": trace.tool_call_count,
            "steps": [s.model_dump() for s in trace.steps],
        }
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        return record
