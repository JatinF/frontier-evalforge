"""Six concrete verifiable RL environments: Python, Java, SQL, Math, Tool-Use, Agentic."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from evalforge.configuration.settings import get_settings
from evalforge.environments.base import VerifiableTaskEnv
from evalforge.mcp.server import EvalForgeMCPServer
from evalforge.sandbox.docker_runner import DockerContainerSandbox
from evalforge.sandbox.math_parser import safe_parse_math_value
from evalforge.sandbox.runner import IsolatedPythonSandbox
from evalforge.synthetic_data.schemas import EnvironmentType, SyntheticTask

_FORBIDDEN_SQL_TOKENS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM)\b",
    re.IGNORECASE,
)


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            return "\n".join(lines[1:-1]).strip()
    return stripped


class PythonTaskEnv(VerifiableTaskEnv):
    """Isolated subprocess execution environment for Python coding & debugging tasks."""

    def __init__(self, task: SyntheticTask) -> None:
        super().__init__(task)
        settings = get_settings()
        self.sandbox: IsolatedPythonSandbox | DockerContainerSandbox
        if settings.strict_container_isolation:
            self.sandbox = DockerContainerSandbox(
                runtime=settings.sandbox_docker_runtime,
                timeout_seconds=task.execution_constraints.timeout_seconds,
                max_output_bytes=task.execution_constraints.max_output_bytes,
            )
        else:
            self.sandbox = IsolatedPythonSandbox(
                timeout_seconds=task.execution_constraints.timeout_seconds,
                max_output_bytes=task.execution_constraints.max_output_bytes,
            )

    def _evaluate_action(self, action: str) -> tuple[float, bool, dict[str, Any]]:
        code = _strip_code_fences(action)
        res = self.sandbox.execute_test_cases(
            candidate_code=code,
            test_cases=self.task.grader_config.test_cases,
            timeout_seconds=self.task.execution_constraints.timeout_seconds,
        )
        score = res.passed_cases / max(res.total_cases, 1)
        self._state["feedback"] = res.stderr or f"passed {res.passed_cases}/{res.total_cases}"
        info = {
            "passed": res.passed,
            "score": score,
            "passed_cases": res.passed_cases,
            "total_cases": res.total_cases,
            "stderr": res.stderr,
            "timed_out": res.timed_out,
            "security_violation": res.security_violation,
            "duration_ms": res.duration_ms,
        }
        return score, True, info


class JavaTaskEnv(VerifiableTaskEnv):
    """Java verification environment using javac/java when available or static verifier fallback."""

    def _evaluate_action(self, action: str) -> tuple[float, bool, dict[str, Any]]:
        code = _strip_code_fences(action)
        javac = shutil.which("javac")
        java = shutil.which("java")

        if javac and java:
            return self._run_with_jdk(code, javac, java)
        return self._run_static_verifier(code)

    def _run_with_jdk(self, code: str, javac: str, java: str) -> tuple[float, bool, dict[str, Any]]:
        """Compile AND execute candidate Java Solution against functional test harness."""
        test_cases = self.task.grader_config.test_cases
        driver_lines = [
            "public class Driver {",
            "  public static void main(String[] args) {",
            "    int passed = 0;",
        ]
        for _idx, tc in enumerate(test_cases):
            nums = tc.get("nums")
            thresh = int(tc.get("threshold", 0))
            expected = int(tc.get("expected", 0))
            arr_lit = "null" if nums is None else "new int[]{" + ",".join(str(int(x)) for x in nums) + "}"
            driver_lines.append(
                f"    if (Solution.sumAbove({arr_lit}, {thresh}) == {expected}) passed++;"
            )
        driver_lines.append('    System.out.println("PASSED=" + passed);')
        driver_lines.append("  }")
        driver_lines.append("}")

        with tempfile.TemporaryDirectory(prefix="evalforge_java_") as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "Solution.java").write_text(code, encoding="utf-8")
            (tmp / "Driver.java").write_text("\n".join(driver_lines), encoding="utf-8")
            compile_proc = subprocess.run(
                [javac, "Solution.java", "Driver.java"],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=self.task.execution_constraints.timeout_seconds,
                check=False,
            )
            if compile_proc.returncode != 0:
                return 0.0, True, {
                    "passed": False,
                    "score": 0.0,
                    "runtime_mode": "jdk_execution",
                    "stderr": compile_proc.stderr[:2048],
                }
            run_proc = subprocess.run(
                [java, "-Xmx128m", "Driver"],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=self.task.execution_constraints.timeout_seconds,
                check=False,
            )
            if run_proc.returncode != 0:
                return 0.0, True, {
                    "passed": False,
                    "score": 0.0,
                    "runtime_mode": "jdk_execution",
                    "stderr": run_proc.stderr[:2048],
                }
            passed_cases = 0
            for line in run_proc.stdout.splitlines():
                if line.startswith("PASSED="):
                    passed_cases = int(line.split("=", 1)[1].strip())
            total = max(len(test_cases), 1)
            score = passed_cases / total
            return score, True, {
                "passed": passed_cases == len(test_cases) and len(test_cases) > 0,
                "score": score,
                "passed_cases": passed_cases,
                "total_cases": len(test_cases),
                "runtime_mode": "jdk_execution",
                "stderr": run_proc.stderr[:1024],
            }

    def _run_static_verifier(self, code: str) -> tuple[float, bool, dict[str, Any]]:
        """Honest static verification when JDK is unavailable on host."""
        has_class = "class Solution" in code
        has_method = "sumAbove" in code and "int[]" in code
        has_null_guard = "null" in code
        has_loop_and_compare = ("for" in code or "while" in code) and (">" in code)
        checks = [has_class, has_method, has_null_guard, has_loop_and_compare]
        score = sum(checks) / len(checks)
        passed = all(checks)
        return score, True, {
            "passed": passed,
            "score": score,
            "runtime_mode": "static_verifier_no_jdk",
            "checks": {
                "has_class": has_class,
                "has_method": has_method,
                "has_null_guard": has_null_guard,
                "has_loop_and_compare": has_loop_and_compare,
            },
        }


class SQLTaskEnv(VerifiableTaskEnv):
    """Read-only SQLite fixture environment verifying query outputs against reference SQL."""

    def _evaluate_action(self, action: str) -> tuple[float, bool, dict[str, Any]]:
        query = _strip_code_fences(action).strip()
        if not query:
            return 0.0, True, {"passed": False, "score": 0.0, "error": "empty_query"}
        if _FORBIDDEN_SQL_TOKENS.search(query):
            return 0.0, True, {
                "passed": False,
                "score": 0.0,
                "error": "security_violation: write_or_ddl_not_allowed",
            }
        fixture = self.task.grader_config.sql_fixture
        conn = sqlite3.connect(":memory:")
        try:
            cur = conn.cursor()
            for stmt in fixture.get("ddl", []):
                cur.execute(stmt)
            for stmt in fixture.get("seed", []):
                cur.execute(stmt)
            conn.commit()
            cur.execute("PRAGMA query_only = ON;")

            ref_rows = cur.execute(self.task.reference_solution).fetchall()
            cand_rows = cur.execute(query).fetchall()
            passed = cand_rows == ref_rows
            score = 1.0 if passed else 0.0
            return score, True, {
                "passed": passed,
                "score": score,
                "expected_rows": ref_rows,
                "actual_rows": cand_rows,
            }
        except sqlite3.Error as exc:
            return 0.0, True, {"passed": False, "score": 0.0, "error": f"sql_error: {exc}"}
        finally:
            conn.close()


class MathTaskEnv(VerifiableTaskEnv):
    """Mathematical and exact-match reasoning environment with SymPy equivalence."""

    def _evaluate_action(self, action: str) -> tuple[float, bool, dict[str, Any]]:
        cleaned = _strip_code_fences(action).strip()
        expected = self.task.grader_config.expected_answer
        tol = self.task.grader_config.tolerance

        if self.task.grader_config.grader_type == "exact_match":
            passed = cleaned == str(expected).strip()
            return (1.0 if passed else 0.0), True, {
                "passed": passed,
                "score": 1.0 if passed else 0.0,
                "expected": str(expected),
                "actual": cleaned,
            }

        try:
            cand_val = safe_parse_math_value(cleaned)
            exp_val = safe_parse_math_value(str(expected))
            diff = abs(cand_val - exp_val)
            passed = diff <= tol
            return (1.0 if passed else 0.0), True, {
                "passed": passed,
                "score": 1.0 if passed else 0.0,
                "expected": str(expected),
                "actual": cleaned,
                "abs_error": float(diff),
            }
        except Exception as exc:
            return 0.0, True, {
                "passed": False,
                "score": 0.0,
                "error": f"parse_error: {exc}",
                "actual": cleaned,
            }


class ToolUseTaskEnv(VerifiableTaskEnv):
    """Verifiable tool selection & argument generation environment backed by EvalForgeMCPServer."""

    def __init__(self, task: SyntheticTask, mcp_server: EvalForgeMCPServer | None = None) -> None:
        super().__init__(task)
        self.mcp_server = mcp_server or EvalForgeMCPServer()

    def _evaluate_action(self, action: str) -> tuple[float, bool, dict[str, Any]]:
        raw = _strip_code_fences(action)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            return 0.0, True, {"passed": False, "score": 0.0, "error": f"invalid_json: {exc}"}

        tool_name = payload.get("tool")
        arguments = payload.get("arguments", {})
        expected = self.task.grader_config.expected_answer or {}
        if not isinstance(tool_name, str) or not isinstance(arguments, dict):
            return 0.0, True, {"passed": False, "score": 0.0, "error": "missing_tool_or_arguments"}

        tool_res = self.mcp_server.call_tool(tool_name, arguments, caller_role="agent")
        tool_match = tool_name == expected.get("tool")
        args_match = arguments == expected.get("arguments")
        exec_ok = bool(tool_res.get("ok"))
        passed = tool_match and args_match and exec_ok
        score = (0.4 if tool_match else 0.0) + (0.4 if args_match else 0.0) + (0.2 if exec_ok else 0.0)
        return round(score, 4), True, {
            "passed": passed,
            "score": round(score, 4),
            "tool_match": tool_match,
            "args_match": args_match,
            "tool_response": tool_res,
        }


class AgenticWorkflowEnv(VerifiableTaskEnv):
    """Multi-step agentic workflow environment supporting sequential tool calls and completion."""

    def __init__(self, task: SyntheticTask, mcp_server: EvalForgeMCPServer | None = None) -> None:
        super().__init__(task)
        self.mcp_server = mcp_server or EvalForgeMCPServer()

    def _evaluate_action(self, action: str) -> tuple[float, bool, dict[str, Any]]:
        raw = _strip_code_fences(action)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            return 0.0, True, {"passed": False, "score": 0.0, "error": f"invalid_json: {exc}"}

        # Support either full plan submission {"steps": [...]} or single-step action dict
        if "steps" in payload and isinstance(payload["steps"], list):
            tool_outputs: list[dict[str, Any]] = []
            final_answer: str | None = None
            for step_obj in payload["steps"]:
                act = step_obj.get("action")
                if act == "call_tool":
                    res = self.mcp_server.call_tool(
                        str(step_obj.get("tool", "")),
                        dict(step_obj.get("arguments", {})),
                        caller_role="agent",
                    )
                    tool_outputs.append(res)
                elif act == "finish":
                    final_answer = str(step_obj.get("final_answer", "")).strip()

            expected = str(self.task.grader_config.expected_answer).strip()
            all_tools_ok = bool(tool_outputs) and all(o.get("ok") for o in tool_outputs)
            answer_ok = final_answer == expected
            passed = all_tools_ok and answer_ok
            score = (0.5 if all_tools_ok else 0.0) + (0.5 if answer_ok else 0.0)
            return score, True, {
                "passed": passed,
                "score": score,
                "tool_outputs": tool_outputs,
                "final_answer": final_answer,
                "expected_answer": expected,
            }

        act = payload.get("action")
        if act == "call_tool":
            res = self.mcp_server.call_tool(
                str(payload.get("tool", "")),
                dict(payload.get("arguments", {})),
                caller_role="agent",
            )
            self._state["feedback"] = json.dumps(res)
            return (0.1 if res.get("ok") else 0.0), False, {"tool_response": res, "passed": False}

        if act == "finish":
            final_answer = str(payload.get("final_answer", "")).strip()
            expected = str(self.task.grader_config.expected_answer).strip()
            passed = final_answer == expected
            return (1.0 if passed else 0.0), True, {
                "passed": passed,
                "score": 1.0 if passed else 0.0,
                "final_answer": final_answer,
                "expected_answer": expected,
            }

        return 0.0, False, {"passed": False, "error": f"unknown_action: {act}"}


def create_environment(
    task: SyntheticTask, mcp_server: EvalForgeMCPServer | None = None
) -> VerifiableTaskEnv:
    """Factory returning the appropriate Gymnasium environment for a task."""
    mapping: dict[EnvironmentType, type[VerifiableTaskEnv]] = {
        EnvironmentType.PYTHON: PythonTaskEnv,
        EnvironmentType.JAVA: JavaTaskEnv,
        EnvironmentType.SQL: SQLTaskEnv,
        EnvironmentType.MATH: MathTaskEnv,
        EnvironmentType.TOOL_USE: ToolUseTaskEnv,
        EnvironmentType.AGENTIC: AgenticWorkflowEnv,
    }
    env_cls = mapping[task.environment_type]
    if env_cls in (ToolUseTaskEnv, AgenticWorkflowEnv):
        return env_cls(task, mcp_server=mcp_server)  # type: ignore[call-arg]
    return env_cls(task)
