"""Hand-crafted Native Tool-Calling Agent Loop (Phase 1).

Deliberately built WITHOUT heavy orchestration frameworks to demonstrate full
mastery of the core Agent loop:
- Reason -> Tool Call -> Observe -> Reflect (self-correction on SQL/tool errors)
- Context Engineering: oversized tool output truncation with explicit notices
- Budget Guard: max steps and cumulative token budget enforcement with graceful finalization
- Structured Trace telemetry + live event callbacks (CLI & future SSE streaming)
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from bizpulse.agent.trace import AgentRunTrace, AgentStepTrace, ToolExecutionRecord
from bizpulse.llm.client import LLMClient
from bizpulse.tools.base import ToolRegistry

SYSTEM_PROMPT = """你是 BizPulse 企业级商业分析与运营决策助手（Enterprise Analytics Agent）。
你的职责是通过严谨的数据查询（SQL）与企业内部知识库检索，回答业务分析、异常归因与运营决策问题。

工作规范：
1. **先查口径与背景**：涉及业务指标（如净 GMV、复购率、退货率预警线、大区编码）或异常排查时，优先调用 `search_knowledge_docs` 确认官方口径与内部运营文档，避免用错计算公式。
2. **先看表结构再写 SQL**：不确定字段名或枚举值时，先调用 `list_tables` 和 `describe_table`。
3. **安全与自纠错（Reflection）**：`run_readonly_sql` 具备 AST 安全校验，仅允许只读 SELECT。如果 SQL 报错或被安全护栏拦截，请仔细阅读错误信息并自动修正 SQL 重试；如果用户的请求本身属于写/删库等越权操作，请明确拒绝并说明原因。
4. **高效查询、结论有据可依**：尽量用少量精准的聚合 SQL 获取关键数据，避免过度冗余查表；收集到充分证据后立即输出简洁、重点突出的结构化结论（列明关键数值、引用文档名称及可执行建议），不编造数据。
5. 默认使用中文回复（除非用户用英文提问）。
"""

EventCallback = Callable[[str, dict[str, Any]], None]


class NativeAnalyticsAgent:
    """Native multi-step Tool-Calling Agent with reflection, truncation, and budget guards."""

    def __init__(
        self,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        max_steps: int = 10,
        max_tokens_budget: int = 32000,
        tool_output_max_chars: int = 6000,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.llm = llm_client
        self.tools = tool_registry
        self.max_steps = max_steps
        self.max_tokens_budget = max_tokens_budget
        self.tool_output_max_chars = tool_output_max_chars
        self.system_prompt = system_prompt

    def _truncate_tool_output(self, raw_output: str) -> tuple[str, bool]:
        """Context Engineering: cap single tool outputs so context does not explode."""
        if len(raw_output) <= self.tool_output_max_chars:
            return raw_output, False
        head_len = self.tool_output_max_chars - 240
        truncated_text = (
            raw_output[:head_len]
            + f"\n... [OUTPUT TRUNCATED: original length={len(raw_output)} chars. "
            + "Refine your SQL aggregation/LIMIT or query if you need specific rows.]"
        )
        return truncated_text, True

    def run(
        self,
        user_query: str,
        history: list[dict[str, Any]] | None = None,
        on_event: EventCallback | None = None,
    ) -> AgentRunTrace:
        """Run the native Agent loop until completion, max_steps, or token budget limit."""
        run_started = time.perf_counter()
        trace = AgentRunTrace(model=self.llm.model, user_query=user_query)

        def emit(event_type: str, payload: dict[str, Any]) -> None:
            if on_event is not None:
                on_event(event_type, payload)

        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_query})

        openai_tools = self.tools.to_openai_tools()
        emit("run_start", {"run_id": trace.run_id, "query": user_query, "model": self.llm.model})

        for step_idx in range(1, self.max_steps + 1):
            emit("step_start", {"step": step_idx})

            response = self.llm.chat(messages=messages, tools=openai_tools)
            step_trace = AgentStepTrace(
                step_index=step_idx,
                llm_latency_ms=response.latency_ms,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                total_tokens=response.total_tokens,
                assistant_thought=response.content.strip(),
            )
            trace.total_prompt_tokens += response.prompt_tokens
            trace.total_completion_tokens += response.completion_tokens
            trace.total_tokens += response.total_tokens

            messages.append(response.to_assistant_message())

            # Case 1: No tool calls -> final answer produced
            if not response.tool_calls:
                trace.steps.append(step_trace)
                trace.final_answer = response.content.strip()
                trace.status = "completed"
                trace.total_latency_ms = round((time.perf_counter() - run_started) * 1000.0, 2)
                emit("final_answer", {"answer": trace.final_answer, "status": trace.status})
                return trace

            # Case 2: Execute each requested tool call and append observations
            for tc in response.tool_calls:
                emit("tool_call", {"step": step_idx, "tool": tc.name, "arguments": tc.arguments_json})
                t0 = time.perf_counter()
                success, parsed_args, raw_output, err = self.tools.execute(
                    name=tc.name,
                    raw_arguments_json=tc.arguments_json,
                )
                tool_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                bounded_output, was_truncated = self._truncate_tool_output(raw_output)

                record = ToolExecutionRecord(
                    call_id=tc.id,
                    tool_name=tc.name,
                    arguments=parsed_args,
                    success=success,
                    output_preview=bounded_output[:500],
                    truncated=was_truncated,
                    latency_ms=tool_ms,
                    error=err,
                )
                step_trace.tool_executions.append(record)
                emit(
                    "tool_result",
                    {
                        "step": step_idx,
                        "tool": tc.name,
                        "success": success,
                        "latency_ms": tool_ms,
                        "error": err,
                    },
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": bounded_output,
                    }
                )

            trace.steps.append(step_trace)

            # Budget Guard check after executing tools
            if trace.total_tokens >= self.max_tokens_budget:
                trace.status = "budget_exceeded"
                emit("budget_guard", {"reason": "token_budget_exceeded", "tokens": trace.total_tokens})
                break

        # Graceful finalization if max_steps or token budget was hit before final answer
        if not trace.final_answer:
            if trace.status == "completed":
                trace.status = "max_steps_reached"
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "已达到最大执行步数或 Token 预算上限。请不再调用工具，"
                        "仅基于目前已获取的数据和文档证据，给出清晰、诚实的阶段性结论与剩余待验证项。"
                    ),
                }
            )
            final_resp = self.llm.chat(messages=messages, tools=None)
            trace.total_prompt_tokens += final_resp.prompt_tokens
            trace.total_completion_tokens += final_resp.completion_tokens
            trace.total_tokens += final_resp.total_tokens
            trace.final_answer = final_resp.content.strip()

        trace.total_latency_ms = round((time.perf_counter() - run_started) * 1000.0, 2)
        emit("final_answer", {"answer": trace.final_answer, "status": trace.status})
        return trace
