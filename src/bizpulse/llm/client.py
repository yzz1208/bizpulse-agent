"""OpenAI-compatible LLM client with usage, latency tracking, and clean tool-call parsing."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI


@dataclass(frozen=True)
class ToolCallRequest:
    """Normalized tool invocation emitted by the LLM."""

    id: str
    name: str
    arguments_json: str


@dataclass(frozen=True)
class LLMResponse:
    """Structured LLM completion result with telemetry."""

    content: str
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    finish_reason: str | None = None

    def to_assistant_message(self) -> dict[str, Any]:
        """Convert back to OpenAI Chat Completions assistant message dict."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_json},
                }
                for tc in self.tool_calls
            ]
        return msg


class LLMClient:
    """Thin, testable wrapper over the OpenAI Chat Completions API."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float = 0.1,
        timeout_seconds: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError(
                "LLM_API_KEY is empty. Please configure it in your local .env file."
            )
        self.model = model
        self.temperature = temperature
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=2,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        stream: bool = True,
    ) -> LLMResponse:
        """Execute one chat completion turn and return normalized response + telemetry.

        Uses SSE streaming accumulation by default so long reasoning / report
        generations never trigger idle HTTP read timeouts on OpenAI-compatible gateways.
        """
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        started = time.perf_counter()

        if not stream:
            completion = self._client.chat.completions.create(**kwargs)
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            choice = completion.choices[0]
            message = choice.message
            raw_tool_calls = message.tool_calls or []
            tool_calls = [
                ToolCallRequest(
                    id=tc.id,
                    name=tc.function.name,
                    arguments_json=tc.function.arguments or "{}",
                )
                for tc in raw_tool_calls
            ]
            usage = completion.usage
            prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
            completion_tokens = getattr(usage, "completion_tokens", 0) or 0
            total_tokens = getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens)
            return LLMResponse(
                content=message.content or "",
                tool_calls=tool_calls,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency_ms=latency_ms,
                model=completion.model or self.model,
                finish_reason=choice.finish_reason,
            )

        # Streaming accumulation path (prevents non-streaming read timeouts on reasoning models)
        kwargs["stream"] = True
        kwargs["stream_options"] = {"include_usage": True}

        content_parts: list[str] = []
        tc_acc: dict[int, dict[str, str]] = {}
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        model_name = self.model
        finish_reason: str | None = None

        response_stream = self._client.chat.completions.create(**kwargs)
        for chunk in response_stream:
            if getattr(chunk, "model", None):
                model_name = chunk.model
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                prompt_tokens = getattr(usage, "prompt_tokens", 0) or prompt_tokens
                completion_tokens = getattr(usage, "completion_tokens", 0) or completion_tokens
                total_tokens = getattr(usage, "total_tokens", 0) or (
                    prompt_tokens + completion_tokens
                )
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.finish_reason:
                finish_reason = choice.finish_reason
            delta = choice.delta
            if delta is None:
                continue
            if delta.content:
                content_parts.append(delta.content)
            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    entry = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc_delta.id:
                        entry["id"] = tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            entry["name"] += tc_delta.function.name
                        if tc_delta.function.arguments:
                            entry["arguments"] += tc_delta.function.arguments

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        tool_calls = [
            ToolCallRequest(
                id=entry["id"] or f"call_{idx}",
                name=entry["name"],
                arguments_json=entry["arguments"] or "{}",
            )
            for idx, entry in sorted(tc_acc.items())
            if entry["name"]
        ]
        return LLMResponse(
            content="".join(content_parts),
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens or (prompt_tokens + completion_tokens),
            latency_ms=latency_ms,
            model=model_name,
            finish_reason=finish_reason,
        )
