"""Reproducible local benchmarking suite measuring throughput, scaling, and recovery."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from evalforge.contamination.detector import ContaminationDetector
from evalforge.distributed.executor import DistributedEvaluator
from evalforge.model_adapters.adapters import DeterministicDevAdapter
from evalforge.synthetic_data.generator import SyntheticTaskGenerator
from evalforge.synthetic_data.validator import ReferenceSolutionValidator
from evalforge.taxonomy.engine import TaxonomyEngine


async def run_local_benchmark(
    dataset_size: int = 1000,
    eval_sample_size: int = 60,
    worker_counts: tuple[int, ...] = (1, 4),
) -> dict[str, Any]:
    """Execute real local benchmarks and return measured timings (zero fabricated metrics)."""
    # 1. Synthetic generation throughput
    t0 = time.perf_counter()
    gen = SyntheticTaskGenerator(seed=2026, dataset_version="v1.0.0-bench")
    tasks = gen.generate_dataset(count=dataset_size)
    gen_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Taxonomy coverage
    taxonomy = TaxonomyEngine()
    coverage = taxonomy.compute_coverage(tasks)

    # 3. Reference validation on sample
    sample_tasks = tasks[:eval_sample_size]
    t1 = time.perf_counter()
    validator = ReferenceSolutionValidator()
    validated, val_report = validator.validate_batch(sample_tasks)
    val_ms = (time.perf_counter() - t1) * 1000.0

    # 4. Contamination detection with seeded duplicates
    seeded = list(sample_tasks)
    seeded.append(sample_tasks[0].model_copy(update={"task_id": "seeded-exact-dup"}))
    seeded.append(
        sample_tasks[1].model_copy(
            update={
                "task_id": "seeded-near-dup",
                "instruction": sample_tasks[1].instruction + " Ensure deterministic output.",
            }
        )
    )
    t2 = time.perf_counter()
    detector = ContaminationDetector()
    _, contam_report = detector.scan(seeded)
    contam_ms = (time.perf_counter() - t2) * 1000.0

    # 5. Distributed worker scaling & transient failure recovery
    adapter = DeterministicDevAdapter(model_identifier="deterministic-bench-v1")
    scaling_results: list[dict[str, Any]] = []
    for nw in worker_counts:
        evaluator = DistributedEvaluator(num_workers=nw, max_retries=2)
        res = await evaluator.run_batch(
            validated,
            adapter,
            simulated_transient_failures={validated[0].task_id} if nw > 1 else None,
        )
        scaling_results.append(
            {
                "workers": nw,
                "tasks_completed": len(res.outcomes),
                "tasks_failed": len(res.failed_task_ids),
                "retries_performed": res.retries_performed,
                "wall_time_ms": res.wall_time_ms,
                "throughput_tasks_per_sec": round(
                    len(res.outcomes) / max(res.wall_time_ms / 1000.0, 1e-6), 2
                ),
                "backend_used": res.backend_used,
            }
        )

    return {
        "execution_mode": "deterministic_dev_local_benchmark",
        "dataset_generation": {
            "requested_tasks": dataset_size,
            "generated_tasks": len(tasks),
            "duration_ms": round(gen_ms, 2),
            "tasks_per_sec": round(len(tasks) / max(gen_ms / 1000.0, 1e-6), 2),
        },
        "taxonomy_coverage": {
            "total_subcategories": coverage["total_subcategories"],
            "covered_subcategories": coverage["covered_subcategories"],
            "coverage_ratio": coverage["subcategory_coverage_ratio"],
            "by_difficulty": coverage["by_difficulty"],
        },
        "reference_validation": {
            "sample_size": len(sample_tasks),
            "validated": val_report.validated,
            "rejected": val_report.rejected,
            "duration_ms": round(val_ms, 2),
        },
        "contamination_detection": {
            "scanned_tasks": contam_report.total_tasks,
            "quarantined_count": contam_report.quarantined_count,
            "exact_duplicates": contam_report.exact_duplicates,
            "near_duplicates": contam_report.near_duplicates,
            "semantic_matches": contam_report.semantic_matches,
            "duration_ms": round(contam_ms, 2),
        },
        "distributed_scaling": scaling_results,
    }


def run_local_benchmark_sync(dataset_size: int = 1000, eval_sample_size: int = 60) -> dict[str, Any]:
    """Synchronous wrapper for CLI and scripts."""
    return asyncio.run(run_local_benchmark(dataset_size=dataset_size, eval_sample_size=eval_sample_size))
