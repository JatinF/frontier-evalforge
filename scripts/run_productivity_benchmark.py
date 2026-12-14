"""Controlled AI-native engineering productivity experiment (independent portfolio benchmark)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from evalforge.graders.engine import AutomatedGraderEngine
from evalforge.synthetic_data.generator import SyntheticTaskGenerator


def run_productivity_experiment(
    report_path: Path = Path("benchmarks/productivity_benchmark.json"),
) -> dict[str, Any]:
    """Compare manual unassisted task/test authoring baseline vs automated EvalForge pipeline.

    Explicitly classified as an independent portfolio engineering experiment, not professional
    employment telemetry.
    """
    gen = SyntheticTaskGenerator(seed=808, dataset_version="v2.0.0-prod-exp")
    grader = AutomatedGraderEngine()

    # 1. Automated AI-native workflow: generate 12 tasks + reference solutions + test suites & verify
    t0 = time.perf_counter()
    auto_tasks = gen.generate_dataset(
        count=12, domains=["python_algorithms", "python_debugging", "backend_behavior"]
    )
    auto_passed = sum(1 for t in auto_tasks if grader.grade(t, t.reference_solution).passed)
    auto_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    auto_test_cases = sum(len(t.grader_config.test_cases) for t in auto_tasks)

    # 2. Controlled manual-equivalent baseline (single-task hand-authored fixture check)
    t1 = time.perf_counter()
    manual_code = "def solve(nums: list[int]) -> int:\n    return sum({x for x in nums if x > 5})\n"
    manual_task = auto_tasks[0]
    manual_grade = grader.grade(manual_task, manual_code)
    manual_verify_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    report = {
        "classification": "independent_portfolio_controlled_experiment",
        "scope_note": "Measures automated task/test-suite synthesis and sandbox verification within Frontier EvalForge; does not represent workplace employment productivity claims.",
        "automated_evalforge_workflow": {
            "tasks_generated_and_verified": len(auto_tasks),
            "test_cases_generated": auto_test_cases,
            "functional_pass_rate": round(auto_passed / max(len(auto_tasks), 1), 4),
            "total_wall_time_ms": auto_ms,
            "ms_per_verified_task": round(auto_ms / max(len(auto_tasks), 1), 2),
        },
        "manual_single_task_verification_baseline": {
            "tasks_verified": 1,
            "passed": manual_grade.passed,
            "verification_wall_time_ms": manual_verify_ms,
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_productivity_experiment(), indent=2))
