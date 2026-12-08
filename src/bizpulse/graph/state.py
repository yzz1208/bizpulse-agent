"""Typed LangGraph state and structured Planner schemas."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field


class AnalysisPlan(BaseModel):
    """Structured execution plan produced by the Planner / Router node."""

    intent: Literal["knowledge_only", "sql_analytics", "root_cause_report", "blocked_unsafe"] = (
        "root_cause_report"
    )
    need_rag: bool = True
    need_sql: bool = True
    need_sandbox: bool = False
    rag_queries: list[str] = Field(
        default_factory=list,
        description="1-3 concise queries for internal metric definitions, SOPs, or ops docs.",
    )
    sql_goals: list[str] = Field(
        default_factory=list,
        description="Specific quantitative questions to query from the SQL database.",
    )
    sandbox_goal: str = Field(
        default="",
        description="Optional Python statistical verification or chart generation goal.",
    )
    reasoning: str = Field(default="", description="Brief rationale for the routing decision.")


class BizPulseGraphState(TypedDict, total=False):
    """Shared state passed across LangGraph multi-agent nodes."""

    user_query: str
    history: list[dict[str, Any]]
    plan: dict[str, Any]
    route_taken: list[str]

    # Specialist outputs
    rag_hits: list[dict[str, Any]]
    rag_summary: str
    sql_results: list[dict[str, Any]]
    sql_summary: str
    sandbox_output: dict[str, Any]
    chart_paths: list[str]

    # Final output & observability
    final_answer: str
    status: str
    step_traces: list[dict[str, Any]]
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
