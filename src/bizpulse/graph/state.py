"""Typed LangGraph state, structured Planner schemas, and HITL ticket draft models."""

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
    need_ticket: bool = False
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
    ticket_goal: str = Field(
        default="",
        description="If user requests drafting/submitting an ops escalation or carrier-switch ticket.",
    )
    reasoning: str = Field(default="", description="Brief rationale for the routing decision.")


class OpsTicketDraft(BaseModel):
    """Structured operational escalation ticket drafted for HITL approval."""

    severity: Literal["P1", "P2"] = "P1"
    title: str
    target_region: str = "East China"
    carrier: str = "SwiftLine"
    action_plan: str
    estimated_impact: str


class BizPulseGraphState(TypedDict, total=False):
    """Shared state passed across LangGraph multi-agent nodes."""

    thread_id: str
    user_query: str
    history: list[dict[str, Any]]
    memory_context: str
    plan: dict[str, Any]
    route_taken: list[str]

    # Specialist outputs
    rag_hits: list[dict[str, Any]]
    rag_summary: str
    sql_results: list[dict[str, Any]]
    sql_summary: str
    sandbox_output: dict[str, Any]
    chart_paths: list[str]

    # HITL ticket draft & approval outcome
    ticket_draft: dict[str, Any]
    ticket_result: dict[str, Any]

    # Final output & observability
    final_answer: str
    status: str
    step_traces: list[dict[str, Any]]
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
