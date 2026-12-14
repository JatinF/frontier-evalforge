"""Standalone worker process for executing distributed evaluation batches."""

from __future__ import annotations

import asyncio
import json

from evalforge.configuration.settings import get_settings
from evalforge.distributed.executor import DistributedEvaluator
from evalforge.model_adapters.adapters import DeterministicDevAdapter
from evalforge.synthetic_data.generator import SyntheticTaskGenerator


async def run_worker_smoke(task_count: int = 12) -> dict[str, object]:
    """Run a bounded multi-worker batch to verify worker readiness."""
    settings = get_settings()
    gen = SyntheticTaskGenerator(seed=101, dataset_version="worker-smoke")
    tasks = gen.generate_dataset(count=task_count)
    adapter = DeterministicDevAdapter(model_identifier="worker-smoke-dev")
    evaluator = DistributedEvaluator(
        num_workers=settings.worker_concurrency,
        use_ray=settings.enable_ray,
    )
    res = await evaluator.run_batch(tasks, adapter)
    return {
        "backend": res.backend_used,
        "workers": len(res.workers),
        "completed": len(res.outcomes),
        "failed": len(res.failed_task_ids),
        "wall_time_ms": res.wall_time_ms,
    }


def main() -> None:
    report = asyncio.run(run_worker_smoke())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
