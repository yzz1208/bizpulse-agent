"""MCP Client bridge managing a persistent stdio JSON-RPC session to BizPulse MCPServer."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Self

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


class MCPToolBridge:
    """Thread-safe persistent MCP stdio client exposing dynamic tool discovery and invocation.

    Runs the asyncio MCP session inside a single dedicated lifecycle task on a
    background event loop thread so anyio cancel scopes are entered and exited
    in the exact same task, while synchronous callers can invoke tools cleanly
    without re-spawning the MCP server subprocess on every tool call.
    """

    def __init__(
        self,
        server_module: str = "bizpulse.mcp_server.analytics_server",
        cwd: Path | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.server_module = server_module
        self.cwd = cwd
        self.extra_env = extra_env or {}

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: ClientSession | None = None
        self._stop_event: asyncio.Event | None = None
        self._ready_event = threading.Event()
        self._startup_error: BaseException | None = None
        self._lifecycle_done = threading.Event()
        self._discovered_tools: list[dict[str, Any]] = []

    async def _session_lifecycle(self) -> None:
        """Single owner task that enters & exits stdio_client + ClientSession safely."""
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env.update(self.extra_env)

        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", self.server_module],
            env=env,
            cwd=str(self.cwd) if self.cwd else None,
        )
        self._stop_event = asyncio.Event()
        try:
            async with (
                stdio_client(params) as (read_stream, write_stream),
                ClientSession(read_stream, write_stream) as session,
            ):
                await session.initialize()
                tools_resp = await session.list_tools()
                self._discovered_tools = [
                    {
                        "name": t.name,
                        "description": t.description or "",
                        "input_schema": (
                            getattr(t, "input_schema", None)
                            or getattr(t, "inputSchema", {})
                        ),
                    }
                    for t in tools_resp.tools
                ]
                self._session = session
                self._ready_event.set()
                await self._stop_event.wait()
        except BaseException as exc:  # noqa: BLE001 - propagate startup error to caller thread
            self._startup_error = exc
            self._ready_event.set()
        finally:
            self._session = None
            self._lifecycle_done.set()

    def _run_background_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._session_lifecycle())
        finally:
            loop.close()

    def connect(self, timeout: float = 20.0) -> list[dict[str, Any]]:
        """Start the MCP stdio server subprocess and perform MCP initialize + list_tools."""
        if self._session is not None:
            return list(self._discovered_tools)

        self._ready_event.clear()
        self._lifecycle_done.clear()
        self._startup_error = None

        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=self._run_background_loop, args=(loop,), daemon=True)
        thread.start()
        self._loop = loop
        self._thread = thread

        if not self._ready_event.wait(timeout=timeout):
            self.close()
            raise TimeoutError(f"Timed out waiting {timeout}s for MCP server startup.")
        if self._startup_error is not None:
            err = self._startup_error
            self.close()
            raise err
        return list(self._discovered_tools)

    def close(self) -> None:
        """Signal the lifecycle task to exit cleanly in its own task and join the thread."""
        if self._loop is None:
            return
        try:
            if self._stop_event is not None and not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._stop_event.set)
            self._lifecycle_done.wait(timeout=10.0)
            if self._thread is not None:
                self._thread.join(timeout=5.0)
        finally:
            self._loop = None
            self._thread = None
            self._stop_event = None
            self._session = None

    def __enter__(self) -> Self:
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def discovered_tools(self) -> list[dict[str, Any]]:
        return list(self._discovered_tools)

    def to_openai_tools(self, only_names: set[str] | None = None) -> list[dict[str, Any]]:
        """Convert dynamically discovered MCP tool schemas into OpenAI Function Calling format."""
        result = []
        for tool in self._discovered_tools:
            if only_names is not None and tool["name"] not in only_names:
                continue
            result.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool["description"],
                        "parameters": tool["input_schema"],
                    },
                }
            )
        return result

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """Invoke an MCP tool over JSON-RPC stdio and parse the JSON payload."""
        if self._session is None or self._loop is None:
            raise RuntimeError("MCPToolBridge is not connected. Call connect() first.")

        async def _invoke() -> Any:
            assert self._session is not None
            return await self._session.call_tool(name=name, arguments=arguments or {})

        res = asyncio.run_coroutine_threadsafe(_invoke(), self._loop).result(timeout=timeout)
        is_error = bool(getattr(res, "is_error", getattr(res, "isError", False)))
        text_parts = [
            block.text for block in res.content if getattr(block, "type", None) == "text"
        ]
        raw_text = "\n".join(text_parts).strip()
        if not raw_text:
            return {"ok": not is_error, "data": None}
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                return parsed
            return {"ok": not is_error, "data": parsed}
        except json.JSONDecodeError:
            return {"ok": not is_error, "data": raw_text}

    def read_resource(self, uri: str, timeout: float = 15.0) -> str:
        """Read an MCP Resource by URI (e.g., bizpulse://schema)."""
        if self._session is None or self._loop is None:
            raise RuntimeError("MCPToolBridge is not connected. Call connect() first.")

        async def _read() -> Any:
            assert self._session is not None
            return await self._session.read_resource(uri)

        res = asyncio.run_coroutine_threadsafe(_read(), self._loop).result(timeout=timeout)
        parts = [getattr(item, "text", "") for item in res.contents]
        return "\n".join(p for p in parts if p)
