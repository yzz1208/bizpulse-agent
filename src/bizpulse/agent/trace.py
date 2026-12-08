"""Structured observability trace models for Agent runs."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class ToolExecutionRecord(BaseModel):
    """Single tool execution telemetry record."""

    call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    success: bool
    output_preview: str
    truncated: bool = False
    latency_ms: float = 0.0
    error: str | None = None


class AgentStepTrace(BaseModel):
    """Telemetry for one Reason-Act-Observe iteration."""

    step_index: int
    llm_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    assistant_thought: str = ""
    tool_executions: list[ToolExecutionRecord] = Field(default_factory=list)


class AgentRunTrace(BaseModel):
    """Complete end-to-end execution trace for a user query."""

    run_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    started_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    model: str = ""
    user_query: str
    final_answer: str = ""
    status: str = "completed"  # completed | max_steps_reached | budget_exceeded | error
    steps: list[AgentStepTrace] = Field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_latency_ms: float = 0.0

    @property
    def tool_call_count(self) -> int:
        return sum(len(s.tool_executions) for s in self.steps)
