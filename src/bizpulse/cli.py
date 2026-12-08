"""Rich CLI interface for BizPulse Agent (Phase 1)."""

from __future__ import annotations

import argparse
import sys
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
from bizpulse.guardrails.sql_guard import SQLGuardrail
from bizpulse.llm.client import LLMClient
from bizpulse.tools.builtin import build_default_tool_registry

console = Console()


def _build_agent() -> NativeAnalyticsAgent:
    settings = get_settings()
    db_path = settings.resolve_path(settings.db_path)
    knowledge_dir = settings.resolve_path(settings.knowledge_dir)

    if not db_path.exists():
        console.print("[yellow]Database not found — seeding deterministic dataset...[/yellow]")
        seed_database(db_path)

    db = ReadOnlyDatabase(db_path)
    guardrail = SQLGuardrail(allowed_tables=db.ALLOWED_TABLES, max_rows=settings.sql_max_rows)
    registry = build_default_tool_registry(db=db, guardrail=guardrail, knowledge_dir=knowledge_dir)
    llm = LLMClient(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    return NativeAnalyticsAgent(
        llm_client=llm,
        tool_registry=registry,
        max_steps=settings.agent_max_steps,
        max_tokens_budget=settings.agent_max_tokens_budget,
        tool_output_max_chars=settings.tool_output_max_chars,
    )


def _render_trace_summary(trace: AgentRunTrace) -> None:
    table = Table(title=f"Agent Trace Summary (run_id={trace.run_id})")
    table.add_column("Step", justify="right", style="cyan")
    table.add_column("LLM Latency", justify="right")
    table.add_column("Tokens (P/C)", justify="right")
    table.add_column("Tools Called", style="magenta")

    for step in trace.steps:
        tool_desc = (
            ", ".join(
                f"{t.tool_name} ({'OK' if t.success else 'ERR'}, {t.latency_ms:.0f}ms)"
                for t in step.tool_executions
            )
            or "Final Answer"
        )
        table.add_row(
            str(step.step_index),
            f"{step.llm_latency_ms:.0f}ms",
            f"{step.prompt_tokens}/{step.completion_tokens}",
            tool_desc,
        )

    console.print(table)
    console.print(
        f"[dim]Status: {trace.status} | Model: {trace.model} | "
        f"Total Tokens: {trace.total_tokens} | Total Latency: {trace.total_latency_ms:.0f}ms | "
        f"Tool Calls: {trace.tool_call_count}[/dim]"
    )


def _make_cli_callback(verbose: bool) -> Any:
    def on_event(event_type: str, payload: dict[str, Any]) -> None:
        if not verbose:
            return
        if event_type == "tool_call":
            args_preview = str(payload.get("arguments", ""))
            if len(args_preview) > 160:
                args_preview = args_preview[:160] + "..."
            console.print(
                f"  [bold cyan]Step {payload['step']} -> Tool:[/bold cyan] "
                f"[yellow]{payload['tool']}[/yellow] [dim]{args_preview}[/dim]"
            )
        elif event_type == "tool_result":
            status_str = "[green]OK[/green]" if payload["success"] else f"[red]ERR: {payload['error']}[/red]"
            console.print(
                f"     [dim]Result ({payload['latency_ms']:.0f}ms):[/dim] {status_str}"
            )

    return on_event


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bizpulse",
        description="BizPulse Enterprise Analytics Agent CLI (Phase 1: Native Tool-Calling Loop)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    seed_parser = subparsers.add_parser("seed", help="Create or reset the enterprise SQLite database")
    seed_parser.add_argument("--force", action="store_true", help="Overwrite existing database")

    ask_parser = subparsers.add_parser("ask", help="Run a single analytical query")
    ask_parser.add_argument("query", type=str, help="Question for the analytics agent")
    ask_parser.add_argument("--quiet", action="store_true", help="Hide live tool-call logs")
    ask_parser.add_argument("--no-trace", action="store_true", help="Hide trace summary table")

    chat_parser = subparsers.add_parser("chat", help="Start an interactive multi-turn CLI session")
    chat_parser.add_argument("--quiet", action="store_true", help="Hide live tool-call logs")

    args = parser.parse_args(argv)

    if args.command == "seed":
        settings = get_settings()
        target = settings.resolve_path(settings.db_path)
        counts = seed_database(target, force=args.force)
        console.print(Panel(f"Database ready at [green]{target}[/green]\nCounts: {counts}"))
        return 0

    agent = _build_agent()

    if args.command == "ask":
        console.print(Panel(args.query, title="User Query", border_style="blue"))
        trace = agent.run(args.query, on_event=_make_cli_callback(not args.quiet))
        console.print(Panel(Markdown(trace.final_answer), title="BizPulse Analysis", border_style="green"))
        if not args.no_trace:
            _render_trace_summary(trace)
        return 0

    if args.command == "chat":
        console.print(
            Panel(
                "BizPulse Interactive Analytics Shell (type 'exit' or 'quit' to stop)",
                border_style="cyan",
            )
        )
        history: list[dict[str, Any]] = []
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
            trace = agent.run(user_input, history=history, on_event=_make_cli_callback(not args.quiet))
            console.print(Panel(Markdown(trace.final_answer), title="BizPulse", border_style="green"))
            _render_trace_summary(trace)
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": trace.final_answer})
            # Keep rolling history window bounded
            if len(history) > 10:
                history = history[-10:]

    return 0


if __name__ == "__main__":
    sys.exit(main())
