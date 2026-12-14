"""Controlled AI-native engineering productivity experiment (independent portfolio benchmark)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from evalforge.distributed.executor import DistributedEvaluator
from evalforge.graders.engine import AutomatedGraderEngine
from evalforge.model_adapters.adapters import DeterministicDevAdapter
from evalforge.synthetic_data.generator import SyntheticTaskGenerator


async def run_productivity_experiment(
    report_path: Path = Path("benchmarks/productivity_benchmark.json"),
) -> dict[str, Any]:
    """Compare sequential single-task verification baseline vs automated parallel EvalForge pipeline.

    Explicitly classified as an independent portfolio engineering experiment, not professional
    employment telemetry.
    """
    gen = SyntheticTaskGenerator(seed=808, dataset_version="v2.0.0-prod-exp")
    grader = AutomatedGraderEngine()
    tasks = gen.generate_dataset(
        count=16, domains=["python_algorithms", "python_debugging", "backend_behavior"]
    )
    total_test_cases = sum(len(t.grader_config.test_cases) for t in tasks)

    # 1. Sequential unassisted single-worker verification baseline
    t0 = time.perf_counter()
    seq_passed = sum(1 for t in tasks if grader.grade(t, t.reference_solution).passed)
    seq_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # 2. Automated parallel EvalForge workflow (4 workers, automated test synthesis & grading)
    t1 = time.perf_counter()
    adapter = DeterministicDevAdapter(
        model_identifier="ref-perfect-verifier",
        capability_accuracy={"software_engineering": 1.0, "data_engineering": 1.0},
        default_accuracy=1.0,
    )
    dist_res = await DistributedEvaluator(num_workers=4).run_batch(tasks, adapter)
    par_passed = sum(1 for o in dist_res.outcomes if o.grade.passed)
    par_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    speedup = round(seq_ms / max(par_ms, 1e-6), 2)
    report = {
        "classification": "independent_portfolio_controlled_experiment",
        "scope_note": "Measures automated task/test-suite synthesis and parallel sandbox verification within Frontier EvalForge; does not represent workplace employment productivity claims.",
        "task_count": len(tasks),
        "test_cases_generated": total_test_cases,
        "sequential_baseline": {
            "passed": seq_passed,
            "functional_pass_rate": round(seq_passed / max(len(tasks), 1), 4),
            "wall_time_ms": seq_ms,
            "ms_per_task": round(seq_ms / max(len(tasks), 1), 2),
        },
        "automated_parallel_evalforge_workflow": {
            "workers": 4,
            "passed": par_passed,
            "functional_pass_rate": round(par_passed / max(len(tasks), 1), 4),
            "wall_time_ms": par_ms,
            "ms_per_task": round(par_ms / max(len(tasks), 1), 2),
        },
        "measured_speedup_factor": speedup,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_productivity_experiment()), indent=2))
