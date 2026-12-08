"""Pydantic request & response schemas for BizPulse FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatStreamRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000, description="User analytical question")
    thread_id: str | None = Field(
        default=None,
        description="Conversation thread ID for checkpoint persistence and rolling memory.",
    )


class HitlResumeRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, description="Paused LangGraph thread_id")
    decision: Literal["approved", "rejected"]
    edited_ticket: dict[str, Any] | None = Field(
        default=None,
        description="Optional human-edited fields overriding the drafted ticket before commit.",
    )
    reviewer_note: str = Field(default="", max_length=1000)


class MemoryCreateRequest(BaseModel):
    content: str = Field(..., min_length=2, max_length=500)
    category: str = Field(default="preference", max_length=40)
