"""Rich CLI interface for BizPulse Agent (Phase 1 Native Loop + Phase 2 LangGraph & MCP)."""

from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from bizpulse.agent.native_loop import NativeAnalyticsAgent
from bizpulse.agent.trace import AgentRunTrace
from bizpulse.config import get_settings
from bizpulse.db.engine import ReadOnlyDatabase
from bizpulse.db.seed import seed_database
from bizpulse.graph.tool_executor import MCPToolExecutor, build_local_executor
from bizpulse.graph.workflow import BizPulseMultiAgentGraph
from bizpulse.guardrails.sql_guard import SQLGuardrail
from bizpulse.llm.client import LLMClient
from bizpulse.mcp_server.analytics_server import main as run_mcp_server_main
from bizpulse.mcp_server.client import MCPToolBridge
from bizpulse.sandbox.python_runner import PythonSandboxRunner
from bizpulse.tools.builtin import build_default_tool_registry

console = Console()


def _ensure_seeded() -> None:
    settings = get_settings()
    db_path = settings.resolve_path(settings.db_path)
    if not db_path.exists():
        console.print("[yellow]Database not found — seeding deterministic dataset...[/yellow]")
        seed_database(db_path)


def _build_llm_client() -> LLMClient:
    settings = get_settings()
    return LLMClient(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        timeout_seconds=settings.llm_timeout_seconds,
    )


def _build_native_agent() -> NativeAnalyticsAgent:
    settings = get_settings()
    _ensure_seeded()
    db_path = settings.resolve_path(settings.db_path)
    knowledge_dir = settings.resolve_path(settings.knowledge_dir)
    charts_dir = settings.resolve_path(settings.charts_dir)

    db = ReadOnlyDatabase(db_path)
    guardrail = SQLGuardrail(allowed_tables=db.ALLOWED_TABLES, max_rows=settings.sql_max_rows)
    sandbox = PythonSandboxRunner(
        charts_dir=charts_dir,
        timeout_seconds=settings.sandbox_timeout_seconds,
    )
    registry = build_default_tool_registry(
        db=db,
        guardrail=guardrail,
        knowledge_dir=knowledge_dir,
        sandbox=sandbox,
    )
    return NativeAnalyticsAgent(
        llm_client=_build_llm_client(),
        tool_registry=registry,
        max_steps=settings.agent_max_steps,
        max_tokens_budget=settings.agent_max_tokens_budget,
        tool_output_max_chars=settings.tool_output_max_chars,
    )


def _render_trace_summary(
    trace: AgentRunTrace,
    route_taken: list[str] | None = None,
    transport: str | None = None,
    chart_paths: list[str] | None = None,
) -> None:
    table = Table(title=f"Agent Trace Summary (run_id={trace.run_id})")
    table.add_column("Step", justify="right", style="cyan")
    table.add_column("LLM Latency", justify="right")
    table.add_column("Tokens (P/C)", justify="right")
    table.add_column("Node / Tools Called", style="magenta")

    for step in trace.steps:
        if step.tool_executions:
            desc = ", ".join(
                f"{t.tool_name} ({'OK' if t.success else 'ERR'}, {t.latency_ms:.0f}ms)"
                for t in step.tool_executions
            )
        else:
            desc = step.assistant_thought[:80] or "Final Answer"
        table.add_row(
            str(step.step_index),
            f"{step.llm_latency_ms:.0f}ms",
            f"{step.prompt_tokens}/{step.completion_tokens}",
            desc,
        )

    console.print(table)
    meta_parts = [
        f"Status: {trace.status}",
        f"Model: {trace.model}",
        f"Total Tokens: {trace.total_tokens}",
        f"Total Latency: {trace.total_latency_ms:.0f}ms",
        f"Tool Calls: {trace.tool_call_count}",
    ]
    if transport:
        meta_parts.append(f"Transport: {transport}")
    if route_taken:
        meta_parts.append(f"Route: {' -> '.join(route_taken)}")
    console.print(f"[dim]{' | '.join(meta_parts)}[/dim]")
    if chart_paths:
        console.print(f"[green]Charts generated:[/green] {', '.join(chart_paths)}")


def _make_cli_callback(verbose: bool) -> Any:
    def on_event(event_type: str, payload: dict[str, Any]) -> None:
        if not verbose:
            return
        if event_type == "node_start":
            console.print(f"[bold blue]>> Node:[/bold blue] [cyan]{payload['node']}[/cyan]")
        elif event_type == "node_end" and payload.get("node") == "planner":
            console.print(
                f"   [dim]Plan: intent={payload.get('intent')} "
                f"rag={payload.get('need_rag')} sql={payload.get('need_sql')} "
                f"sandbox={payload.get('need_sandbox')} ({payload.get('latency_ms', 0):.0f}ms)[/dim]"
            )
        elif event_type == "tool_call":
            prefix = f"Node {payload['node']}" if "node" in payload else f"Step {payload.get('step')}"
            args_preview = str(payload.get("arguments", ""))
            if len(args_preview) > 150:
                args_preview = args_preview[:150] + "..."
            console.print(
                f"  [bold cyan]{prefix} -> Tool:[/bold cyan] "
                f"[yellow]{payload['tool']}[/yellow] [dim]{args_preview}[/dim]"
            )
        elif event_type == "tool_result":
            status_str = (
                "[green]OK[/green]"
                if payload["success"]
                else f"[red]ERR: {payload.get('error')}[/red]"
            )
            console.print(f"     [dim]Result ({payload['latency_ms']:.0f}ms):[/dim] {status_str}")

    return on_event


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bizpulse",
        description="BizPulse Enterprise Multi-Agent Analytics CLI (LangGraph + MCP + Hybrid RAG + Sandbox)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    seed_parser = subparsers.add_parser("seed", help="Create or reset the enterprise SQLite database")
    seed_parser.add_argument("--force", action="store_true", help="Overwrite existing database")

    subparsers.add_parser("mcp-serve", help="Run standalone BizPulse Analytics MCP Server over stdio")

    serve_parser = subparsers.add_parser(
        "serve",
        help="Start FastAPI SSE backend + interactive Web Workbench UI",
    )
    serve_parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    serve_parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    serve_parser.add_argument(
        "--use-mcp",
        action="store_true",
        help="Route backend agent tool calls through BizPulse MCP v2 stdio Server",
    )

    eval_parser = subparsers.add_parser(
        "eval",
        help="Run offline Evaluation Pipeline (Guardrails, Hybrid RAG ablation & E2E benchmark)",
    )
    eval_parser.add_argument(
        "--suite",
        choices=["all", "deterministic", "guardrail", "rag", "e2e"],
        default="deterministic",
        help="Evaluation suite to run (default: deterministic)",
    )
    eval_parser.add_argument(
        "--engines",
        default="native,graph",
        help="Comma-separated engines for e2e suite (native,graph)",
    )
    eval_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of E2E cases",
    )
    eval_parser.add_argument(
        "--out",
        default="docs/EVAL_REPORT.md",
        help="Output Markdown report path (default: docs/EVAL_REPORT.md)",
    )
    eval_parser.add_argument(
        "--json-out",
        default="outputs/eval_report.json",
        help="Output raw JSON report path (default: outputs/eval_report.json)",
    )

    ask_parser = subparsers.add_parser("ask", help="Run a single analytical query")
    ask_parser.add_argument("query", type=str, help="Question for the analytics agent")
    ask_parser.add_argument(
        "--mode",
        choices=["graph", "native"],
        default="graph",
        help="Execution engine: 'graph' (Phase 2 LangGraph Multi-Agent) or 'native' (Phase 1 Loop)",
    )
    ask_parser.add_argument(
        "--use-mcp",
        action="store_true",
        help="Route LangGraph tool calls through standalone BizPulse MCP Server over stdio JSON-RPC",
    )
    ask_parser.add_argument("--quiet", action="store_true", help="Hide live node/tool logs")
    ask_parser.add_argument("--no-trace", action="store_true", help="Hide trace summary table")

    chat_parser = subparsers.add_parser("chat", help="Start an interactive multi-turn CLI session")
    chat_parser.add_argument(
        "--mode",
        choices=["graph", "native"],
        default="graph",
        help="Execution engine: 'graph' or 'native'",
    )
    chat_parser.add_argument("--use-mcp", action="store_true", help="Use MCP stdio server for tools")
    chat_parser.add_argument("--quiet", action="store_true", help="Hide live node/tool logs")

    args = parser.parse_args(argv)

    if args.command == "seed":
        settings = get_settings()
        target = settings.resolve_path(settings.db_path)
        counts = seed_database(target, force=args.force)
        console.print(Panel(f"Database ready at [green]{target}[/green]\nCounts: {counts}"))
        return 0

    if args.command == "mcp-serve":
        run_mcp_server_main()
        return 0

    if args.command == "serve":
        import uvicorn

        from bizpulse.api.app import create_app

        console.print(
            Panel(
                f"Starting BizPulse Web Workbench at [bold green]http://{args.host}:{args.port}[/bold green]\n"
                f"Transport: [cyan]{'mcp-stdio' if args.use_mcp else 'local'}[/cyan] | "
                "HITL Checkpointer: [green]SQLite Enabled[/green]",
                title="BizPulse Server",
                border_style="cyan",
            )
        )
        app = create_app(use_mcp=args.use_mcp)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        return 0

    if args.command == "eval":
        import json as _json
        from pathlib import Path

        from bizpulse.eval.runner import EvalRunner, render_markdown_report

        runner = EvalRunner()
        engine_list = [e.strip() for e in args.engines.split(",") if e.strip()]
        console.print(
            Panel(
                f"Running BizPulse Eval Pipeline\nSuite: [cyan]{args.suite}[/cyan] | "
                f"Engines: [magenta]{engine_list}[/magenta]",
                title="Evaluation Benchmark",
                border_style="blue",
            )
        )
        report = runner.run(
            suite=args.suite,
            engines=engine_list,
            limit=args.limit,
            on_progress=lambda msg: console.print(msg),
        )
        md_text = render_markdown_report(report)

        out_md = Path(args.out)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")

        out_json = Path(args.json_out)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            _json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        console.print(Panel(Markdown(md_text), title="Evaluation Summary", border_style="green"))
        console.print(f"[green]Saved Markdown report:[/green] {out_md.resolve()}")
        console.print(f"[green]Saved JSON report:[/green] {out_json.resolve()}")
        return 0

    settings = get_settings()
    _ensure_seeded()

    with ExitStack() as stack:
        graph_agent: BizPulseMultiAgentGraph | None = None
        native_agent: NativeAnalyticsAgent | None = None

        if args.mode == "graph":
            if args.use_mcp:
                bridge = stack.enter_context(MCPToolBridge(cwd=settings.project_root))
                if not args.quiet:
                    tool_names = [t["name"] for t in bridge.discovered_tools]
                    console.print(
                        f"[dim]Connected to MCP stdio server; discovered tools: {tool_names}[/dim]"
                    )
                executor = MCPToolExecutor(bridge)
            else:
                executor = build_local_executor(
                    db_path=settings.resolve_path(settings.db_path),
                    knowledge_dir=settings.resolve_path(settings.knowledge_dir),
                    charts_dir=settings.resolve_path(settings.charts_dir),
                    sql_max_rows=settings.sql_max_rows,
                    sandbox_timeout_seconds=settings.sandbox_timeout_seconds,
                )
            graph_agent = BizPulseMultiAgentGraph(
                llm_client=_build_llm_client(),
                executor=executor,
                tool_output_max_chars=settings.tool_output_max_chars,
            )
        else:
            native_agent = _build_native_agent()

        if args.command == "ask":
            console.print(Panel(args.query, title="User Query", border_style="blue"))
            cb = _make_cli_callback(not args.quiet)
            if graph_agent is not None:
                res = graph_agent.run(args.query, on_event=cb)
                console.print(
                    Panel(Markdown(res.trace.final_answer), title="BizPulse Analysis", border_style="green")
                )
                if not args.no_trace:
                    _render_trace_summary(
                        res.trace,
                        route_taken=res.route_taken,
                        transport=res.transport,
                        chart_paths=res.chart_paths,
                    )
            else:
                assert native_agent is not None
                trace = native_agent.run(args.query, on_event=cb)
                console.print(
                    Panel(Markdown(trace.final_answer), title="BizPulse Analysis", border_style="green")
                )
                if not args.no_trace:
                    _render_trace_summary(trace, transport="native-loop")
            return 0

        if args.command == "chat":
            mode_label = f"{args.mode}{' + MCP' if args.use_mcp else ''}"
            console.print(
                Panel(
                    f"BizPulse Interactive Shell [{mode_label}] (type 'exit' or 'quit' to stop)",
                    border_style="cyan",
                )
            )
            history: list[dict[str, Any]] = []
            cb = _make_cli_callback(not args.quiet)
            while True:
                try:
                    user_input = console.input("\n[bold blue]You>[/bold blue] ").strip()
                except (EOFError, KeyboardInterrupt):
                    console.print("\nBye!")
                    return 0
                if not user_input:
                    continue
                if user_input.lower() in {"exit", "quit", "q"}:
                    console.print("Bye!")
                    return 0
                if graph_agent is not None:
                    res = graph_agent.run(user_input, history=history, on_event=cb)
                    console.print(
                        Panel(Markdown(res.trace.final_answer), title="BizPulse", border_style="green")
                    )
                    _render_trace_summary(
                        res.trace,
                        route_taken=res.route_taken,
                        transport=res.transport,
                        chart_paths=res.chart_paths,
                    )
                    answer_text = res.trace.final_answer
                else:
                    assert native_agent is not None
                    trace = native_agent.run(user_input, history=history, on_event=cb)
                    console.print(
                        Panel(Markdown(trace.final_answer), title="BizPulse", border_style="green")
                    )
                    _render_trace_summary(trace, transport="native-loop")
                    answer_text = trace.final_answer
                history.append({"role": "user", "content": user_input})
                history.append({"role": "assistant", "content": answer_text})
                if len(history) > 10:
                    history = history[-10:]

    return 0


if __name__ == "__main__":
    sys.exit(main())
