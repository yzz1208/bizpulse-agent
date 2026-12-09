"""FastAPI application with real-time SSE streaming, HITL resume, memory & observability APIs."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from langgraph.checkpoint.sqlite import SqliteSaver

from bizpulse import __version__
from bizpulse.api.schemas import ChatStreamRequest, HitlResumeRequest, MemoryCreateRequest
from bizpulse.config import get_settings
from bizpulse.db.seed import seed_database
from bizpulse.graph.tool_executor import MCPToolExecutor, build_local_executor
from bizpulse.graph.workflow import BizPulseMultiAgentGraph, MultiAgentRunResult
from bizpulse.llm.client import LLMClient
from bizpulse.mcp_server.client import MCPToolBridge
from bizpulse.memory.store import BizPulseStateStore
from bizpulse.observability.telemetry import ObservabilityHub, compute_trace_metrics

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _sse_frame(event_type: str, payload: dict[str, Any]) -> str:
    data_str = json.dumps(payload, ensure_ascii=False, default=str)
    return f"event: {event_type}\ndata: {data_str}\n\n"


def _chart_urls(chart_paths: list[str]) -> list[str]:
    return [f"/api/charts/{Path(p).name}" for p in chart_paths if p]


def create_app(
    *,
    graph: BizPulseMultiAgentGraph | None = None,
    state_store: BizPulseStateStore | None = None,
    charts_dir: Path | None = None,
    use_mcp: bool = False,
) -> FastAPI:
    """Create the BizPulse FastAPI application (supports DI for clean testing)."""
    settings = get_settings()
    resolved_charts = (charts_dir or settings.resolve_path(settings.charts_dir)).resolve()
    resolved_charts.mkdir(parents=True, exist_ok=True)
    obs_hub = ObservabilityHub(
        traces_dir=settings.resolve_path(settings.traces_dir),
        langfuse_public_key=settings.langfuse_public_key,
        langfuse_secret_key=settings.langfuse_secret_key,
        langfuse_host=settings.langfuse_host,
    )

    runtime: dict[str, Any] = {
        "graph": graph,
        "state_store": state_store,
        "mcp_bridge": None,
        "checkpoint_conn": None,
        "use_mcp": use_mcp,
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if runtime["state_store"] is None:
            runtime["state_store"] = BizPulseStateStore(
                db_path=settings.resolve_path(settings.state_db_path)
            )

        if runtime["graph"] is None:
            db_path = settings.resolve_path(settings.db_path)
            if not db_path.exists():
                seed_database(db_path)

            ckpt_path = settings.resolve_path(settings.checkpoint_db_path)
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(ckpt_path, check_same_thread=False)
            runtime["checkpoint_conn"] = conn
            checkpointer = SqliteSaver(conn)

            if use_mcp:
                bridge = MCPToolBridge(cwd=settings.project_root)
                bridge.connect()
                runtime["mcp_bridge"] = bridge
                executor = MCPToolExecutor(bridge)
            else:
                executor = build_local_executor(
                    db_path=db_path,
                    knowledge_dir=settings.resolve_path(settings.knowledge_dir),
                    charts_dir=resolved_charts,
                    sql_max_rows=settings.sql_max_rows,
                    sandbox_timeout_seconds=settings.sandbox_timeout_seconds,
                )

            llm = LLMClient(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                model=settings.llm_model,
                temperature=settings.llm_temperature,
                timeout_seconds=settings.llm_timeout_seconds,
            )
            runtime["graph"] = BizPulseMultiAgentGraph(
                llm_client=llm,
                executor=executor,
                checkpointer=checkpointer,
                state_store=runtime["state_store"],
                tool_output_max_chars=settings.tool_output_max_chars,
            )

        try:
            yield
        finally:
            if runtime["mcp_bridge"] is not None:
                runtime["mcp_bridge"].close()
            if runtime["checkpoint_conn"] is not None:
                runtime["checkpoint_conn"].close()

    app = FastAPI(
        title="BizPulse Agent API",
        version=__version__,
        description="Enterprise Multi-Agent Analytics Platform (LangGraph + MCP + HITL + SSE)",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_graph() -> BizPulseMultiAgentGraph:
        g = runtime["graph"]
        if g is None:
            raise HTTPException(status_code=503, detail="Agent graph is not initialized.")
        return g

    def _get_store() -> BizPulseStateStore:
        s = runtime["state_store"]
        if s is None:
            raise HTTPException(status_code=503, detail="State store is not initialized.")
        return s

    # ------------------------------------------------------------------
    # Frontend Workbench & Health
    # ------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    def serve_workbench() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return HTMLResponse("<h1>BizPulse Workbench UI not found.</h1>", status_code=404)
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        g = _get_graph()
        store = _get_store()
        return {
            "status": "ok",
            "version": __version__,
            "model": g.llm.model,
            "transport": g.executor.transport_name,
            "hitl_enabled": g.checkpointer is not None,
            "memory_count": len(store.list_memories(limit=100)),
            "ticket_count": len(store.list_tickets(limit=100)),
            "trace_count": len(store.list_traces(limit=100)),
        }

    # ------------------------------------------------------------------
    # SSE Streaming Chat & HITL Checkpoint Resume
    # ------------------------------------------------------------------
    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatStreamRequest) -> StreamingResponse:
        g = _get_graph()
        store = _get_store()
        thread_id = req.thread_id or f"thr_{uuid4().hex[:10]}"

        # Auto-extract any explicit user preference statements & load bounded context
        captured_memories = store.extract_and_store_preferences(thread_id, req.query)
        session_ctx = store.build_session_context(thread_id)
        memory_prompt = session_ctx.format_prompt_block()
        store.append_turn(thread_id, "user", req.query)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

        def on_event(event_type: str, payload: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (event_type, payload))

        async def _run_worker() -> None:
            try:
                on_event(
                    "run_start",
                    {
                        "thread_id": thread_id,
                        "model": g.llm.model,
                        "transport": g.executor.transport_name,
                        "captured_memories": [m.to_dict() for m in captured_memories],
                        "has_rolling_summary": bool(session_ctx.rolling_summary),
                    },
                )
                result: MultiAgentRunResult = await asyncio.to_thread(
                    g.run,
                    req.query,
                    thread_id=thread_id,
                    history=session_ctx.recent_turns,
                    memory_context=memory_prompt,
                    on_event=on_event,
                )
                chart_urls = _chart_urls(result.chart_paths)
                store.save_run_trace(
                    thread_id=thread_id,
                    trace=result.trace,
                    route_taken=result.route_taken,
                    chart_paths=result.chart_paths,
                    transport=result.transport,
                )
                obs_hub.record(
                    thread_id=thread_id,
                    trace=result.trace,
                    route_taken=result.route_taken,
                    transport=result.transport,
                    chart_paths=result.chart_paths,
                )
                if result.trace.final_answer and not result.interrupted:
                    store.append_turn(thread_id, "assistant", result.trace.final_answer)
                    store.compact_thread_if_needed(thread_id)

                on_event(
                    "final_answer",
                    {
                        "thread_id": thread_id,
                        "run_id": result.trace.run_id,
                        "answer": result.trace.final_answer,
                        "status": result.trace.status,
                        "route": result.route_taken,
                        "chart_urls": chart_urls,
                        "interrupted": result.interrupted,
                    },
                )
                if result.interrupted and result.interrupt_payload:
                    on_event("hitl_interrupt", result.interrupt_payload)

                on_event(
                    "trace_summary",
                    {
                        "run_id": result.trace.run_id,
                        "thread_id": thread_id,
                        "status": result.trace.status,
                        "model": result.trace.model,
                        "transport": result.transport,
                        "route": result.route_taken,
                        "total_tokens": result.trace.total_tokens,
                        "total_latency_ms": result.trace.total_latency_ms,
                        "tool_call_count": result.trace.tool_call_count,
                        "steps": [s.model_dump() for s in result.trace.steps],
                    },
                )
                on_event("done", {"thread_id": thread_id})
            except Exception as exc:  # noqa: BLE001 - stream error gracefully over SSE
                on_event("error", {"message": f"{type(exc).__name__}: {exc}"})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        async def event_generator() -> AsyncIterator[str]:
            worker_task = asyncio.create_task(_run_worker())
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    yield _sse_frame(item[0], item[1])
            finally:
                await worker_task

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/chat/resume")
    async def chat_resume(req: HitlResumeRequest) -> StreamingResponse:
        g = _get_graph()
        store = _get_store()
        if g.checkpointer is None:
            raise HTTPException(status_code=400, detail="HITL checkpointer is not enabled.")

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

        def on_event(event_type: str, payload: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (event_type, payload))

        async def _resume_worker() -> None:
            try:
                on_event("resume_start", {"thread_id": req.thread_id, "decision": req.decision})
                result: MultiAgentRunResult = await asyncio.to_thread(
                    g.resume,
                    req.thread_id,
                    decision=req.decision,
                    edited_ticket=req.edited_ticket,
                    reviewer_note=req.reviewer_note,
                    on_event=on_event,
                )
                store.save_run_trace(
                    thread_id=req.thread_id,
                    trace=result.trace,
                    route_taken=result.route_taken,
                    chart_paths=result.chart_paths,
                    transport=result.transport,
                )
                if result.trace.final_answer:
                    store.append_turn(req.thread_id, "assistant", result.trace.final_answer)
                    store.compact_thread_if_needed(req.thread_id)

                on_event(
                    "ticket_resolved",
                    {
                        "thread_id": req.thread_id,
                        "ticket": result.ticket_result,
                        "answer": result.trace.final_answer,
                        "route": result.route_taken,
                    },
                )
                on_event("done", {"thread_id": req.thread_id})
            except Exception as exc:  # noqa: BLE001 - stream error gracefully over SSE
                on_event("error", {"message": f"{type(exc).__name__}: {exc}"})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        async def event_generator() -> AsyncIterator[str]:
            worker_task = asyncio.create_task(_resume_worker())
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    yield _sse_frame(item[0], item[1])
            finally:
                await worker_task

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    # ------------------------------------------------------------------
    # Thread Restoration, Memories, Tickets, Traces & Safe Chart Serving
    # ------------------------------------------------------------------
    @app.get("/api/threads/{thread_id}")
    def get_thread_state(thread_id: str) -> dict[str, Any]:
        g = _get_graph()
        store = _get_store()
        ctx = store.build_session_context(thread_id)
        pending = g.get_pending_interrupt(thread_id)
        return {
            "thread_id": thread_id,
            "total_turns": ctx.total_turns_in_thread,
            "rolling_summary": ctx.rolling_summary,
            "turns": store.get_thread_turns(thread_id),
            "pending_interrupt": pending,
        }

    @app.get("/api/memories")
    def list_memories() -> dict[str, Any]:
        store = _get_store()
        return {"memories": [m.to_dict() for m in store.list_memories(limit=50)]}

    @app.post("/api/memories")
    def create_memory(req: MemoryCreateRequest) -> dict[str, Any]:
        store = _get_store()
        item = store.add_memory(content=req.content, category=req.category)
        return {"memory": item.to_dict()}

    @app.delete("/api/memories/{memory_id}")
    def delete_memory(memory_id: str) -> dict[str, Any]:
        store = _get_store()
        deleted = store.delete_memory(memory_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Memory not found.")
        return {"deleted": True, "memory_id": memory_id}

    @app.get("/api/tickets")
    def list_tickets() -> dict[str, Any]:
        store = _get_store()
        return {"tickets": [t.to_dict() for t in store.list_tickets(limit=50)]}

    @app.get("/api/traces")
    def list_traces() -> dict[str, Any]:
        store = _get_store()
        return {"traces": store.list_traces(limit=30)}

    @app.get("/api/metrics")
    def get_observability_metrics() -> dict[str, Any]:
        store = _get_store()
        traces = store.list_traces(limit=200)
        return {
            "metrics": compute_trace_metrics(traces),
            "langfuse_enabled": obs_hub.langfuse_enabled,
        }

    @app.get("/api/charts/{filename}")
    def serve_chart(filename: str) -> FileResponse:
        if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".png"):
            raise HTTPException(status_code=400, detail="Invalid chart filename.")
        target = (resolved_charts / filename).resolve()
        if target.parent != resolved_charts or not target.exists():
            raise HTTPException(status_code=404, detail="Chart not found.")
        return FileResponse(target, media_type="image/png")

    return app
