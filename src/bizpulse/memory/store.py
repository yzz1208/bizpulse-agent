"""Persistent Agent State Store: Dual-Layer Memory, Context Compaction, Tickets & Traces.

Kept strictly separate from the read-only analytical warehouse (bizpulse.db) to
maintain clean read/write security isolation.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from bizpulse.agent.trace import AgentRunTrace


@dataclass(frozen=True)
class MemoryItem:
    """Long-term user/business preference memory item."""

    memory_id: str
    category: str
    content: str
    source_thread_id: str | None
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "category": self.category,
            "content": self.content,
            "source_thread_id": self.source_thread_id,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class OpsTicket:
    """HITL-reviewed operational escalation ticket."""

    ticket_id: str
    thread_id: str
    severity: str
    title: str
    target_region: str
    carrier: str
    action_plan: str
    estimated_impact: str
    status: str  # approved | rejected
    reviewer_note: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "thread_id": self.thread_id,
            "severity": self.severity,
            "title": self.title,
            "target_region": self.target_region,
            "carrier": self.carrier,
            "action_plan": self.action_plan,
            "estimated_impact": self.estimated_impact,
            "status": self.status,
            "reviewer_note": self.reviewer_note,
            "created_at": self.created_at,
        }


@dataclass
class SessionContext:
    """Bounded prompt context combining rolling summary + recent turns + long-term memory."""

    thread_id: str
    rolling_summary: str = ""
    recent_turns: list[dict[str, Any]] = field(default_factory=list)
    long_term_memories: list[MemoryItem] = field(default_factory=list)
    total_turns_in_thread: int = 0

    def format_prompt_block(self) -> str:
        parts: list[str] = []
        if self.long_term_memories:
            mem_lines = "\n".join(
                f"- [{m.category}] {m.content}" for m in self.long_term_memories
            )
            parts.append(f"【长期记忆 / 用户业务偏好】\n{mem_lines}")
        if self.rolling_summary:
            parts.append(f"【历史对话压缩摘要】\n{self.rolling_summary}")
        if self.recent_turns:
            turn_lines = "\n".join(
                f"- {t['role']}: {t['content'][:500]}" for t in self.recent_turns[-4:]
            )
            parts.append(f"【近期对话上下文】\n{turn_lines}")
        return "\n\n".join(parts)


_STATE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS session_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_summaries (
    thread_id TEXT PRIMARY KEY,
    summary TEXT NOT NULL,
    compacted_through_id INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_memories (
    memory_id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    content TEXT NOT NULL,
    source_thread_id TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ops_tickets (
    ticket_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    title TEXT NOT NULL,
    target_region TEXT NOT NULL,
    carrier TEXT NOT NULL,
    action_plan TEXT NOT NULL,
    estimated_impact TEXT NOT NULL,
    status TEXT NOT NULL,
    reviewer_note TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_traces (
    run_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    user_query TEXT NOT NULL,
    model TEXT NOT NULL,
    transport TEXT NOT NULL,
    status TEXT NOT NULL,
    route_json TEXT NOT NULL,
    chart_paths_json TEXT NOT NULL,
    total_tokens INTEGER NOT NULL,
    total_latency_ms REAL NOT NULL,
    tool_call_count INTEGER NOT NULL,
    trace_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_turns_thread ON session_turns(thread_id, id);
CREATE INDEX IF NOT EXISTS idx_traces_created ON run_traces(created_at DESC);
"""

_PREF_PATTERNS = (
    re.compile(r"(?:请记住|记住|帮我记住)[：:，,\s]*(.{4,120})"),
    re.compile(r"(?:以后默认|后续默认|默认口径|我的偏好是)[：:，,\s]*(.{4,120})"),
)


class BizPulseStateStore:
    """Thread-safe SQLite store for dual-layer memory, compaction, HITL tickets, and traces."""

    def __init__(
        self,
        db_path: Path,
        max_recent_turns: int = 6,
        compact_trigger_turns: int = 8,
    ) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_recent_turns = max_recent_turns
        self.compact_trigger_turns = compact_trigger_turns
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(_STATE_SCHEMA_SQL)

    # ------------------------------------------------------------------
    # Short-Term Session Turns & Rolling Context Compaction
    # ------------------------------------------------------------------
    def append_turn(self, thread_id: str, role: str, content: str) -> int:
        now = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO session_turns(thread_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (thread_id, role, content, now),
            )
            return int(cur.lastrowid or 0)

    def get_thread_turns(self, thread_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, role, content, created_at FROM session_turns "
                "WHERE thread_id = ? ORDER BY id ASC",
                (thread_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_rolling_summary(self, thread_id: str) -> tuple[str, int]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT summary, compacted_through_id FROM session_summaries WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if row is None:
                return "", 0
            return str(row["summary"]), int(row["compacted_through_id"])

    def compact_thread_if_needed(
        self,
        thread_id: str,
        summarizer_fn: Callable[[str, list[dict[str, Any]]], str] | None = None,
    ) -> bool:
        """Compact older uncompacted turns into a rolling summary once window exceeds threshold."""
        turns = self.get_thread_turns(thread_id)
        existing_summary, compacted_through_id = self.get_rolling_summary(thread_id)
        uncompacted = [t for t in turns if t["id"] > compacted_through_id]

        if len(uncompacted) < self.compact_trigger_turns:
            return False

        # Keep the newest `max_recent_turns` raw turns; compact everything older
        to_compact = uncompacted[: -self.max_recent_turns]
        if not to_compact:
            return False

        if summarizer_fn is not None:
            new_summary = summarizer_fn(existing_summary, to_compact).strip()
        else:
            # Deterministic extractive compaction fallback (zero extra LLM latency/cost)
            bullet_lines = [
                f"- [{t['role']}] {t['content'].splitlines()[0][:140]}" for t in to_compact
            ]
            combined = (
                f"{existing_summary}\n" if existing_summary else ""
            ) + "\n".join(bullet_lines)
            new_summary = combined[-1800:].strip()

        new_watermark = int(to_compact[-1]["id"])
        now = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO session_summaries(thread_id, summary, compacted_through_id, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    summary = excluded.summary,
                    compacted_through_id = excluded.compacted_through_id,
                    updated_at = excluded.updated_at
                """,
                (thread_id, new_summary, new_watermark, now),
            )
        return True

    def build_session_context(self, thread_id: str) -> SessionContext:
        """Return rolling summary + recent uncompacted turns + cross-session memories."""
        turns = self.get_thread_turns(thread_id)
        summary, compacted_through_id = self.get_rolling_summary(thread_id)
        recent = [t for t in turns if t["id"] > compacted_through_id][-self.max_recent_turns :]
        memories = self.list_memories(limit=10)
        return SessionContext(
            thread_id=thread_id,
            rolling_summary=summary,
            recent_turns=recent,
            long_term_memories=memories,
            total_turns_in_thread=len(turns),
        )

    # ------------------------------------------------------------------
    # Long-Term User & Business Preference Memory
    # ------------------------------------------------------------------
    def add_memory(
        self,
        content: str,
        category: str = "preference",
        source_thread_id: str | None = None,
    ) -> MemoryItem:
        clean = content.strip()
        if not clean:
            raise ValueError("Memory content cannot be empty.")

        # Deduplicate identical memory text
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM user_memories WHERE content = ?",
                (clean,),
            ).fetchone()
            if existing is not None:
                return MemoryItem(**dict(existing))

            item = MemoryItem(
                memory_id=f"mem_{uuid4().hex[:8]}",
                category=category,
                content=clean,
                source_thread_id=source_thread_id,
                created_at=datetime.now(UTC).isoformat(),
            )
            conn.execute(
                "INSERT INTO user_memories VALUES (?, ?, ?, ?, ?)",
                (
                    item.memory_id,
                    item.category,
                    item.content,
                    item.source_thread_id,
                    item.created_at,
                ),
            )
            return item

    def list_memories(self, limit: int = 20) -> list[MemoryItem]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM user_memories ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [MemoryItem(**dict(r)) for r in rows]

    def delete_memory(self, memory_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM user_memories WHERE memory_id = ?", (memory_id,))
            return cur.rowcount > 0

    def extract_and_store_preferences(self, thread_id: str, user_query: str) -> list[MemoryItem]:
        """Auto-capture explicit user preference statements into long-term memory."""
        saved: list[MemoryItem] = []
        for pattern in _PREF_PATTERNS:
            for match in pattern.finditer(user_query):
                snippet = match.group(1).strip(" 。；;，,")
                if len(snippet) >= 4:
                    saved.append(
                        self.add_memory(
                            content=snippet,
                            category="preference",
                            source_thread_id=thread_id,
                        )
                    )
        return saved

    # ------------------------------------------------------------------
    # HITL Operational Tickets
    # ------------------------------------------------------------------
    def save_ticket(
        self,
        *,
        thread_id: str,
        severity: str,
        title: str,
        target_region: str,
        carrier: str,
        action_plan: str,
        estimated_impact: str,
        status: str,
        reviewer_note: str = "",
    ) -> OpsTicket:
        ticket = OpsTicket(
            ticket_id=f"OPS-{uuid4().hex[:6].upper()}",
            thread_id=thread_id,
            severity=severity,
            title=title,
            target_region=target_region,
            carrier=carrier,
            action_plan=action_plan,
            estimated_impact=estimated_impact,
            status=status,
            reviewer_note=reviewer_note,
            created_at=datetime.now(UTC).isoformat(),
        )
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO ops_tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ticket.ticket_id,
                    ticket.thread_id,
                    ticket.severity,
                    ticket.title,
                    ticket.target_region,
                    ticket.carrier,
                    ticket.action_plan,
                    ticket.estimated_impact,
                    ticket.status,
                    ticket.reviewer_note,
                    ticket.created_at,
                ),
            )
        return ticket

    def list_tickets(self, limit: int = 30) -> list[OpsTicket]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM ops_tickets ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [OpsTicket(**dict(r)) for r in rows]

    # ------------------------------------------------------------------
    # Run Trace Persistence (Observability)
    # ------------------------------------------------------------------
    def save_run_trace(
        self,
        *,
        thread_id: str,
        trace: AgentRunTrace,
        route_taken: list[str],
        chart_paths: list[str],
        transport: str,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO run_traces VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.run_id,
                    thread_id,
                    trace.user_query,
                    trace.model,
                    transport,
                    trace.status,
                    json.dumps(route_taken, ensure_ascii=False),
                    json.dumps(chart_paths, ensure_ascii=False),
                    trace.total_tokens,
                    trace.total_latency_ms,
                    trace.tool_call_count,
                    trace.model_dump_json(),
                    trace.started_at,
                ),
            )

    def list_traces(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, thread_id, user_query, model, transport, status,
                       route_json, chart_paths_json, total_tokens, total_latency_ms,
                       tool_call_count, created_at
                FROM run_traces
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            results = []
            for r in rows:
                d = dict(r)
                d["route"] = json.loads(d.pop("route_json"))
                d["chart_paths"] = json.loads(d.pop("chart_paths_json"))
                results.append(d)
            return results
