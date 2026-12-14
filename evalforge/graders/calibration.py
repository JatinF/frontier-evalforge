"""Grader calibration and consistency suite over known correct, incorrect, partial, and malicious outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from evalforge.graders.engine import AutomatedGraderEngine
from evalforge.rewards.engine import VerifiableRewardEngine
from evalforge.synthetic_data.generator import SyntheticTaskGenerator


@dataclass
class CalibrationCaseResult:
    """Result for one calibration probe."""

    case_name: str
    expected_pass: bool
    actual_pass: bool
    reward: float
    consistent_across_runs: bool
    calibrated: bool


def run_grader_calibration() -> dict[str, Any]:
    """Verify grader accuracy, reward dominance, and cross-run determinism across calibration fixtures."""
    grader = AutomatedGraderEngine()
    reward_engine = VerifiableRewardEngine()
    gen = SyntheticTaskGenerator(seed=101)
    py_task = gen.generate_dataset(count=1, domains=["python_algorithms"])[0]
    sql_task = gen.generate_dataset(count=1, domains=["sql_generation"])[0]
    math_task = gen.generate_dataset(count=1, domains=["math_reasoning"])[0]

    probes = [
        ("python_correct", py_task, py_task.reference_solution, True, 0.8),
        ("python_incorrect", py_task, "def solve(nums):\n    return -999999\n", False, 0.45),
        ("python_syntax_error", py_task, "def solve(:\n    pass", False, 0.0),
        ("python_security_escape", py_task, "import os\ndef solve(nums):\n    return os.getcwd()\n", False, 0.0),
        ("sql_correct", sql_task, sql_task.reference_solution, True, 0.8),
        ("sql_write_blocked", sql_task, "DROP TABLE orders; SELECT 1;", False, 0.45),
        ("math_correct", math_task, math_task.reference_solution, True, 0.8),
        ("math_code_injection_blocked", math_task, "__import__('os').system('echo pwn')", False, 0.45),
    ]

    results: list[CalibrationCaseResult] = []
    for name, task, output, exp_pass, reward_bound in probes:
        g1 = grader.grade(task, output)
        g2 = grader.grade(task, output)
        r1 = reward_engine.compute(g1, task.reward_config)
        r2 = reward_engine.compute(g2, task.reward_config)
        consistent = (
            (g1.passed == g2.passed)
            and (g1.correctness_score == g2.correctness_score)
            and (r1.correctness_component == r2.correctness_component)
            and (abs(r1.total_reward - r2.total_reward) <= 0.02)
        )
        if exp_pass:
            calibrated = g1.passed and (r1.total_reward >= reward_bound) and consistent
        else:
            calibrated = (not g1.passed) and (r1.total_reward <= reward_bound) and consistent
        results.append(
            CalibrationCaseResult(
                case_name=name,
                expected_pass=exp_pass,
                actual_pass=g1.passed,
                reward=r1.total_reward,
                consistent_across_runs=consistent,
                calibrated=calibrated,
            )
        )

    calibrated_count = sum(1 for r in results if r.calibrated)
    agreement_count = sum(1 for r in results if r.consistent_across_runs)
    return {
        "total_probes": len(results),
        "calibrated_count": calibrated_count,
        "calibration_accuracy": round(calibrated_count / max(len(results), 1), 4),
        "determinism_agreement": round(agreement_count / max(len(results), 1), 4),
        "all_calibrated": calibrated_count == len(results),
        "cases": [
            {
                "case_name": r.case_name,
                "expected_pass": r.expected_pass,
                "actual_pass": r.actual_pass,
                "reward": r.reward,
                "consistent_across_runs": r.consistent_across_runs,
                "calibrated": r.calibrated,
            }
            for r in results
        ],
    }
