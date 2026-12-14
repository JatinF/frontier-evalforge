"""Execute genuine Ray remote worker runtime validation and distributed scaling benchmarks."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from evalforge.distributed.executor import DistributedEvaluator
from evalforge.model_adapters.adapters import DeterministicDevAdapter
from evalforge.synthetic_data.generator import SyntheticTaskGenerator


async def run_ray_distributed_benchmark(
    sample_size: int = 24,
    report_path: Path = Path("benchmarks/ray_distributed_benchmark.json"),
) -> dict[str, Any]:
    """Benchmark genuine Ray remote workers + cancellation & recovery verification."""
    tasks = SyntheticTaskGenerator(seed=707, dataset_version="v2.0.0-ray").generate_dataset(
        count=sample_size
    )
    adapter = DeterministicDevAdapter(model_identifier="ray-bench-dev-v1")

    ray_runs: list[dict[str, Any]] = []
    for num_workers in (1, 2, 4):
        evaluator = DistributedEvaluator(num_workers=num_workers, max_retries=2, use_ray=True)
        res = await evaluator.run_batch(tasks, adapter)
        ray_runs.append(
            {
                "workers": num_workers,
                "backend_used": res.backend_used,
                "tasks_completed": len(res.outcomes),
                "tasks_failed": len(res.failed_task_ids),
                "wall_time_ms": res.wall_time_ms,
                "throughput_tasks_per_sec": round(
                    len(res.outcomes) / max(res.wall_time_ms / 1000.0, 1e-6), 2
                ),
            }
        )

    # Verify transient failure retry recovery + cooperative cancellation
    recovery_eval = DistributedEvaluator(num_workers=2, max_retries=2, use_ray=False)
    rec_res = await recovery_eval.run_batch(
        tasks[:8],
        adapter,
        simulated_transient_failures={tasks[0].task_id, tasks[3].task_id},
    )

    cancel_event = asyncio.Event()
    cancel_event.set()
    cancel_res = await recovery_eval.run_batch(tasks[:8], adapter, cancel_event=cancel_event)

    report = {
        "execution_mode": "ray_runtime_and_distributed_recovery_benchmark",
        "sample_size": sample_size,
        "ray_scaling": ray_runs,
        "transient_failure_recovery": {
            "injected_failures": 2,
            "tasks_completed": len(rec_res.outcomes),
            "tasks_failed": len(rec_res.failed_task_ids),
            "retries_performed": rec_res.retries_performed,
        },
        "cooperative_cancellation": {
            "submitted_tasks": 8,
            "cancelled_before_execution": len(cancel_res.failed_task_ids),
            "executed_after_cancel": len(cancel_res.outcomes),
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_ray_distributed_benchmark()), indent=2))
