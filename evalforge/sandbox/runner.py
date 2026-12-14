"""Isolated subprocess sandbox for untrusted model-generated Python code."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORBIDDEN_IMPORTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "shutil",
        "pathlib",
        "urllib",
        "http",
        "ftplib",
        "ctypes",
        "multiprocessing",
        "importlib",
        "pty",
        "signal",
        "resource",
        "webbrowser",
    }
)

FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "__import__", "open", "input"})


@dataclass
class SandboxResult:
    """Result of executing candidate code inside the isolated subprocess sandbox."""

    passed: bool
    passed_cases: int
    total_cases: int
    stdout: str
    stderr: str
    duration_ms: float
    timed_out: bool = False
    security_violation: str | None = None
    case_results: list[dict[str, Any]] | None = None


def static_security_scan(code: str) -> str | None:
    """Reject forbidden imports, dangerous builtins, and dunder escapes before execution."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"syntax_error: {exc.msg} (line {exc.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return f"forbidden_import: {root}"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return f"forbidden_import: {root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return f"forbidden_call: {node.func.id}"
        elif (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("__")
            and node.attr.endswith("__")
            and node.attr not in {"__init__", "__len__", "__iter__", "__next__"}
        ):
            return f"forbidden_dunder_access: {node.attr}"
    return None


class IsolatedPythonSandbox:
    """Executes untrusted Python solutions in a stripped, time-bounded subprocess."""

    def __init__(
        self,
        timeout_seconds: float = 5.0,
        max_output_bytes: int = 65536,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_output_bytes = max_output_bytes

    def execute_test_cases(
        self,
        candidate_code: str,
        test_cases: list[dict[str, Any]],
        entrypoint: str = "solve",
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        """Run candidate code against structured test cases in an isolated temp directory."""
        start = time.perf_counter()
        violation = static_security_scan(candidate_code)
        if violation is not None:
            return SandboxResult(
                passed=False,
                passed_cases=0,
                total_cases=len(test_cases),
                stdout="",
                stderr=violation,
                duration_ms=(time.perf_counter() - start) * 1000.0,
                security_violation=violation,
                case_results=[],
            )

        effective_timeout = timeout_seconds or self.timeout_seconds
        # Expected answers NEVER enter the untrusted child process; only inputs are passed.
        only_inputs = [case.get("input", []) for case in test_cases]
        harness_script = """
import json, sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    code = f.read()
with open(sys.argv[2], "r", encoding="utf-8") as f:
    inputs = json.load(f)
entrypoint = sys.argv[3]

safe_builtins = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "float": float, "int": int,
    "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "pow": pow, "range": range, "reversed": reversed,
    "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "Exception": Exception, "ValueError": ValueError,
    "TypeError": TypeError, "KeyError": KeyError, "IndexError": IndexError,
    "None": None, "True": True, "False": False,
}
ns = {"__builtins__": safe_builtins}
try:
    exec(compile(code, "<candidate>", "exec"), ns, ns)
except Exception as exc:
    print(json.dumps({"error": f"load_error: {exc}", "outputs": []}))
    sys.exit(0)

fn = ns.get(entrypoint)
if not callable(fn):
    print(json.dumps({"error": f"missing_entrypoint: {entrypoint}", "outputs": []}))
    sys.exit(0)

outputs = []
for args in inputs:
    try:
        outputs.append({"ok": True, "value": fn(*args)})
    except Exception as exc:
        outputs.append({"ok": False, "error": str(exc)})

print(json.dumps({"error": None, "outputs": outputs}))
"""

        with tempfile.TemporaryDirectory(prefix="evalforge_sbx_") as tmpdir:
            tmp = Path(tmpdir)
            code_file = tmp / "candidate.py"
            inputs_file = tmp / "inputs.json"
            harness_file = tmp / "harness.py"
            code_file.write_text(candidate_code, encoding="utf-8")
            inputs_file.write_text(json.dumps(only_inputs), encoding="utf-8")
            harness_file.write_text(harness_script, encoding="utf-8")

            # Strip environment variables to avoid secret leakage into sandbox
            clean_env = {
                "PATH": os.environ.get("PATH", ""),
                "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        str(harness_file),
                        str(code_file),
                        str(inputs_file),
                        entrypoint,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    cwd=tmpdir,
                    env=clean_env,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return SandboxResult(
                    passed=False,
                    passed_cases=0,
                    total_cases=len(test_cases),
                    stdout="",
                    stderr=f"sandbox_timeout: exceeded {effective_timeout}s",
                    duration_ms=(time.perf_counter() - start) * 1000.0,
                    timed_out=True,
                    case_results=[],
                )

        duration_ms = (time.perf_counter() - start) * 1000.0
        stdout = proc.stdout[: self.max_output_bytes]
        stderr = proc.stderr[: self.max_output_bytes]
        if proc.returncode != 0:
            return SandboxResult(
                passed=False,
                passed_cases=0,
                total_cases=len(test_cases),
                stdout=stdout,
                stderr=stderr or f"nonzero_exit: {proc.returncode}",
                duration_ms=duration_ms,
                case_results=[],
            )

        try:
            payload = json.loads(stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            return SandboxResult(
                passed=False,
                passed_cases=0,
                total_cases=len(test_cases),
                stdout=stdout,
                stderr=f"malformed_sandbox_output: {stderr}",
                duration_ms=duration_ms,
                case_results=[],
            )

        if payload.get("error"):
            return SandboxResult(
                passed=False,
                passed_cases=0,
                total_cases=len(test_cases),
                stdout=stdout,
                stderr=str(payload["error"]),
                duration_ms=duration_ms,
                case_results=[],
            )

        # Trusted parent-side verification against expected outputs
        raw_outputs = payload.get("outputs", [])
        results: list[dict[str, Any]] = []
        for idx, (case, out) in enumerate(zip(test_cases, raw_outputs, strict=False)):
            expected = case.get("expected")
            ok = bool(out.get("ok")) and (out.get("value") == expected)
            results.append(
                {
                    "index": idx,
                    "passed": ok,
                    "actual": out.get("value"),
                    "expected": expected,
                    "error": out.get("error"),
                }
            )
        passed_cases = sum(1 for r in results if r["passed"])
        return SandboxResult(
            passed=(passed_cases == len(test_cases) and len(test_cases) > 0),
            passed_cases=passed_cases,
            total_cases=len(test_cases),
            stdout=stdout,
            stderr=stderr,
            duration_ms=duration_ms,
            case_results=results,
        )
