"""Security and functional tests for AST-guarded PythonSandboxRunner."""

from pathlib import Path

import pytest

from bizpulse.sandbox.python_runner import PythonSandboxRunner


@pytest.fixture
def sandbox(tmp_path: Path) -> PythonSandboxRunner:
    return PythonSandboxRunner(charts_dir=tmp_path / "charts", timeout_seconds=10.0)


@pytest.mark.parametrize(
    "unsafe_code",
    [
        "import os\nprint(os.environ)",
        "from subprocess import run\nrun(['whoami'])",
        "import pathlib\npathlib.Path('.env').read_text()",
        "open('.env').read()",
        "eval('1+1')",
        "__import__('os').system('echo pwned')",
        "x = ().__class__.__bases__[0].__subclasses__()",
        "import socket\nsocket.gethostname()",
    ],
)
def test_sandbox_blocks_unsafe_code_via_ast(sandbox: PythonSandboxRunner, unsafe_code: str) -> None:
    res = sandbox.run(code=unsafe_code)
    assert res.success is False
    assert res.error is not None
    assert "forbidden" in res.error.lower()


def test_sandbox_computes_pandas_stats_and_generates_chart(sandbox: PythonSandboxRunner) -> None:
    rows = [
        {"month": "2026-07", "return_rate": 5.13, "net_gmv": 120000},
        {"month": "2026-08", "return_rate": 21.66, "net_gmv": 95000},
        {"month": "2026-09", "return_rate": 17.52, "net_gmv": 88000},
    ]
    code = """
avg_rate = round(float(df["return_rate"].mean()), 2)
peak_row = df.loc[df["return_rate"].idxmax()]
plt.figure(figsize=(6, 4))
plt.plot(df["month"], df["return_rate"], marker="o")
plt.title("East China Return Rate Trend")
chart_file = save_chart("east_return_trend")
result = {
    "avg_return_rate": avg_rate,
    "peak_month": str(peak_row["month"]),
    "peak_rate": float(peak_row["return_rate"]),
}
print("DONE", avg_rate)
"""
    res = sandbox.run(code=code, data=rows)
    assert res.success is True, f"Sandbox failed: {res.error} / {res.stderr}"
    assert res.result["peak_month"] == "2026-08"
    assert res.result["peak_rate"] == 21.66
    assert "DONE" in res.stdout
    assert len(res.chart_paths) == 1
    assert Path(res.chart_paths[0]).exists()
    assert Path(res.chart_paths[0]).stat().st_size > 1000


def test_sandbox_enforces_timeout(tmp_path: Path) -> None:
    fast_timeout_sandbox = PythonSandboxRunner(charts_dir=tmp_path / "charts", timeout_seconds=1.5)
    res = fast_timeout_sandbox.run("while True:\n    pass")
    assert res.success is False
    assert "timed out" in (res.error or "").lower()
