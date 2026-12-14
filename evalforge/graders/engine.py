"""Trusted automated grading engine separated from candidate execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from evalforge.environments.envs import create_environment
from evalforge.mcp.server import EvalForgeMCPServer
from evalforge.synthetic_data.schemas import SyntheticTask


@dataclass
class GradeResult:
    """Structured grading output with verifiable evidence."""

    passed: bool
    correctness_score: float
    constraint_score: float
    efficiency_score: float
    grader_type: str
    grader_version: str
    failure_category: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    trajectory_steps: list[dict[str, Any]] = field(default_factory=list)


class AutomatedGraderEngine:
    """Routes tasks to deterministic, execution-based, symbolic, SQL, or trajectory graders."""

    def __init__(self, mcp_server: EvalForgeMCPServer | None = None) -> None:
        self.mcp_server = mcp_server or EvalForgeMCPServer()

    def grade(
        self,
        task: SyntheticTask,
        candidate_output: str,
        latency_ms: float = 0.0,
    ) -> GradeResult:
        """Execute task inside isolated verifiable environment and score independently."""
        env = create_environment(task, mcp_server=self.mcp_server)
        env.reset(seed=task.provenance.seed)
        _, raw_score, terminated, truncated, info = env.step(candidate_output)
        replay = env.get_replay()

        passed = bool(info.get("passed", False))
        correctness = max(0.0, min(1.0, float(info.get("score", raw_score))))
        security_violation = info.get("security_violation")
        timed_out = bool(info.get("timed_out", False))
        output_bytes = len(candidate_output.encode("utf-8"))
        within_output_limit = output_bytes <= task.execution_constraints.max_output_bytes

        constraint_ok = (security_violation is None) and (not timed_out) and within_output_limit
        constraint_score = 1.0 if constraint_ok else 0.0

        timeout_ms = task.execution_constraints.timeout_seconds * 1000.0
        eff_latency = max(latency_ms, replay.total_duration_ms)
        efficiency_score = max(0.0, min(1.0, 1.0 - (eff_latency / max(timeout_ms, 1.0))))

        failure_category: str | None = None
        if not passed:
            if security_violation:
                failure_category = "security_violation"
            elif timed_out:
                failure_category = "timeout"
            elif "syntax_error" in str(info.get("stderr", "")):
                failure_category = "syntax_error"
            elif "invalid_json" in str(info.get("error", "")):
                failure_category = "schema_error"
            elif "sql_error" in str(info.get("error", "")):
                failure_category = "sql_error"
            elif correctness > 0.0:
                failure_category = "partial_correctness"
            else:
                failure_category = "incorrect_output"

        trajectory_steps = [
            {
                "step_index": s.step_index,
                "action": s.action[:2000],
                "reward": s.reward,
                "terminated": s.terminated,
                "truncated": s.truncated,
                "duration_ms": round(s.duration_ms, 3),
                "info": s.info,
            }
            for s in replay.steps
        ]

        return GradeResult(
            passed=passed and constraint_ok,
            correctness_score=round(correctness, 4),
            constraint_score=round(constraint_score, 4),
            efficiency_score=round(efficiency_score, 4),
            grader_type=task.grader_config.grader_type,
            grader_version=task.grader_config.version,
            failure_category=failure_category,
            evidence={
                **info,
                "terminated": terminated,
                "truncated": truncated,
                "output_bytes": output_bytes,
                "constraint_ok": constraint_ok,
            },
            trajectory_steps=trajectory_steps,
        )
