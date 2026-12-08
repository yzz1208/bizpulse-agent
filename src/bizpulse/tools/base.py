"""Pydantic-validated Tool Registry generating OpenAI Function Calling schemas."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError


@dataclass(frozen=True)
class ToolDefinition:
    """Declarative metadata + typed handler for a callable Agent tool."""

    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[[BaseModel], Any]

    def to_openai_tool(self) -> dict[str, Any]:
        schema = self.args_schema.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


class ToolRegistry:
    """Registry that validates tool arguments and dispatches calls safely."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def to_openai_tools(self) -> list[dict[str, Any]]:
        return [tool.to_openai_tool() for tool in self._tools.values()]

    def execute(self, name: str, raw_arguments_json: str) -> tuple[bool, dict[str, Any], str, str | None]:
        """Parse arguments, execute the tool, and return (success, parsed_args, json_output, error)."""
        tool = self._tools.get(name)
        if tool is None:
            err = f"Unknown tool '{name}'. Available tools: {sorted(self._tools.keys())}"
            return False, {}, json.dumps({"ok": False, "error": err}, ensure_ascii=False), err

        try:
            parsed_raw = json.loads(raw_arguments_json) if raw_arguments_json.strip() else {}
            if not isinstance(parsed_raw, dict):
                raise TypeError("Tool arguments must be a JSON object.")
            validated_args = tool.args_schema.model_validate(parsed_raw)
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            err = f"Invalid arguments for tool '{name}': {exc}"
            return False, {}, json.dumps({"ok": False, "error": err}, ensure_ascii=False), err

        args_dict = validated_args.model_dump()
        try:
            result = tool.handler(validated_args)
            payload = {"ok": True, "data": result}
            return True, args_dict, json.dumps(payload, ensure_ascii=False, default=str), None
        except Exception as exc:  # noqa: BLE001 - tool boundary converts runtime errors for LLM reflection
            err = f"{type(exc).__name__}: {exc}"
            payload = {"ok": False, "error": err}
            return False, args_dict, json.dumps(payload, ensure_ascii=False), err
