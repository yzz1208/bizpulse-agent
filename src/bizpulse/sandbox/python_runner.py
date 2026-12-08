"""Isolated Python Analytics Sandbox with AST static validation and subprocess confinement.

Allows the Agent to perform accurate statistical calculations, cost-benefit ledgers,
and matplotlib chart generation on SQL results without exposing host secrets or
arbitrary OS/filesystem/network access.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4


class PythonSandboxError(ValueError):
    """Raised when sandbox code violates static AST security checks."""


@dataclass(frozen=True)
class SandboxExecutionResult:
    """Structured output of a sandboxed Python analytics execution."""

    success: bool
    stdout: str
    stderr: str
    result: Any = None
    chart_paths: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "result": self.result,
            "chart_paths": self.chart_paths,
            "latency_ms": self.latency_ms,
            "error": self.error,
        }


class PythonASTGuard:
    """Static AST analyzer blocking unsafe imports, builtins, and dunder escapes."""

    ALLOWED_MODULES: frozenset[str] = frozenset(
        {
            "math",
            "statistics",
            "json",
            "datetime",
            "collections",
            "itertools",
            "functools",
            "decimal",
            "fractions",
            "re",
            "numpy",
            "pandas",
            "matplotlib",
            "matplotlib.pyplot",
        }
    )

    FORBIDDEN_CALLS: frozenset[str] = frozenset(
        {
            "open",
            "eval",
            "exec",
            "compile",
            "__import__",
            "input",
            "breakpoint",
            "globals",
            "locals",
            "vars",
            "getattr",
            "setattr",
            "delattr",
            "memoryview",
        }
    )

    FORBIDDEN_DUNDERS: frozenset[str] = frozenset(
        {
            "__builtins__",
            "__class__",
            "__bases__",
            "__subclasses__",
            "__mro__",
            "__globals__",
            "__code__",
            "__closure__",
            "__dict__",
            "__import__",
            "__loader__",
            "__spec__",
        }
    )

    def validate(self, code: str) -> str:
        """Validate Python source code via AST; returns cleaned code or raises PythonSandboxError."""
        cleaned = code.strip()
        if not cleaned:
            raise PythonSandboxError("Python code must not be empty.")

        if cleaned.startswith("```"):
            lines = [line for line in cleaned.splitlines() if not line.strip().startswith("```")]
            cleaned = "\n".join(lines).strip()

        try:
            tree = ast.parse(cleaned)
        except SyntaxError as exc:
            raise PythonSandboxError(f"Python syntax error: {exc}") from exc

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if alias.name not in self.ALLOWED_MODULES and root_mod not in self.ALLOWED_MODULES:
                        raise PythonSandboxError(
                            f"Import of module '{alias.name}' is forbidden in analytics sandbox."
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root_mod = mod.split(".")[0]
                if mod not in self.ALLOWED_MODULES and root_mod not in self.ALLOWED_MODULES:
                    raise PythonSandboxError(
                        f"Import from module '{mod}' is forbidden in analytics sandbox."
                    )
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id in self.FORBIDDEN_CALLS:
                    raise PythonSandboxError(
                        f"Call to builtin '{func.id}()' is forbidden in analytics sandbox."
                    )
                if isinstance(func, ast.Attribute) and func.attr in self.FORBIDDEN_CALLS:
                    raise PythonSandboxError(
                        f"Call to attribute '{func.attr}()' is forbidden in analytics sandbox."
                    )
            elif isinstance(node, ast.Attribute):
                if node.attr in self.FORBIDDEN_DUNDERS:
                    raise PythonSandboxError(
                        f"Access to restricted attribute '{node.attr}' is forbidden."
                    )
            elif isinstance(node, ast.Name) and node.id in self.FORBIDDEN_DUNDERS:
                raise PythonSandboxError(
                    f"Reference to restricted identifier '{node.id}' is forbidden."
                )

        return cleaned


_HARNESS_TEMPLATE = textwrap.dedent(
    """
    import json
    import math
    import pathlib
    import statistics
    import sys
    import traceback

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    _payload = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    _charts_dir = pathlib.Path(_payload["charts_dir"])
    _charts_dir.mkdir(parents=True, exist_ok=True)
    _run_tag = _payload["run_tag"]
    _saved_charts = []

    def save_chart(name="chart"):
        safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(name))
        out_path = _charts_dir / f"{_run_tag}_{safe_name or 'chart'}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close("all")
        _saved_charts.append(str(out_path))
        return str(out_path)

    data = _payload["data"]
    df = pd.DataFrame(data) if isinstance(data, list) else pd.DataFrame()
    result = None

    _user_ns = {
        "data": data,
        "df": df,
        "pd": pd,
        "np": np,
        "plt": plt,
        "math": math,
        "statistics": statistics,
        "json": json,
        "save_chart": save_chart,
        "result": result,
    }

    try:
        exec(_payload["code"], _user_ns)
        _final_result = _user_ns.get("result")
        _meta = {
            "ok": True,
            "result": _final_result,
            "chart_paths": _saved_charts,
        }
    except Exception as exc:
        _meta = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "chart_paths": _saved_charts,
        }

    pathlib.Path(sys.argv[2]).write_text(
        json.dumps(_meta, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    """
).strip()


class PythonSandboxRunner:
    """Executes AST-validated Python analytics code inside a secret-free subprocess."""

    def __init__(
        self,
        charts_dir: Path,
        timeout_seconds: float = 15.0,
        max_output_chars: int = 8000,
    ) -> None:
        self.charts_dir = charts_dir.resolve()
        self.charts_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_seconds = timeout_seconds
        self.max_output_chars = max_output_chars
        self.guard = PythonASTGuard()

    def _build_sanitized_env(self) -> dict[str, str]:
        """Strip all API keys & host secrets from the subprocess environment."""
        allow_keys = ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "HOME")
        env = {k: v for k, v in os.environ.items() if k.upper() in allow_keys}
        env["PYTHONIOENCODING"] = "utf-8"
        env["MPLBACKEND"] = "Agg"
        return env

    def run(
        self,
        code: str,
        data: Any = None,
    ) -> SandboxExecutionResult:
        """Validate and execute Python analytics code with optional tabular `data`."""
        started = time.perf_counter()
        try:
            validated_code = self.guard.validate(code)
        except PythonSandboxError as exc:
            return SandboxExecutionResult(
                success=False,
                stdout="",
                stderr="",
                error=str(exc),
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        run_tag = uuid4().hex[:10]
        with tempfile.TemporaryDirectory(prefix="bizpulse_sandbox_") as tmpdir:
            tmp_path = Path(tmpdir)
            harness_file = tmp_path / "harness.py"
            input_file = tmp_path / "input.json"
            output_file = tmp_path / "output.json"

            harness_file.write_text(_HARNESS_TEMPLATE, encoding="utf-8")
            input_file.write_text(
                json.dumps(
                    {
                        "code": validated_code,
                        "data": data if data is not None else [],
                        "charts_dir": str(self.charts_dir),
                        "run_tag": run_tag,
                    },
                    ensure_ascii=False,
                    default=str,
                ),
                encoding="utf-8",
            )

            try:
                proc = subprocess.run(
                    [sys.executable, str(harness_file), str(input_file), str(output_file)],
                    cwd=tmpdir,
                    env=self._build_sanitized_env(),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return SandboxExecutionResult(
                    success=False,
                    stdout="",
                    stderr="",
                    error=f"Execution timed out after {self.timeout_seconds}s.",
                    latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                )

            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            stdout = (proc.stdout or "")[: self.max_output_chars]
            stderr = (proc.stderr or "")[: self.max_output_chars]

            if not output_file.exists():
                return SandboxExecutionResult(
                    success=False,
                    stdout=stdout,
                    stderr=stderr,
                    error=f"Sandbox process exited unexpectedly (code={proc.returncode}).",
                    latency_ms=latency_ms,
                )

            meta = json.loads(output_file.read_text(encoding="utf-8"))
            if not meta.get("ok"):
                return SandboxExecutionResult(
                    success=False,
                    stdout=stdout,
                    stderr=stderr or meta.get("traceback", "")[: self.max_output_chars],
                    chart_paths=meta.get("chart_paths", []),
                    error=meta.get("error", "Unknown sandbox runtime error."),
                    latency_ms=latency_ms,
                )

            return SandboxExecutionResult(
                success=True,
                stdout=stdout,
                stderr=stderr,
                result=meta.get("result"),
                chart_paths=meta.get("chart_paths", []),
                latency_ms=latency_ms,
            )
