"""Distributed bounded worker execution engine with retry, recovery, and optional Ray backend."""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from evalforge.evaluation.harness import EvaluationHarness, TaskEvaluationOutcome
from evalforge.model_adapters.adapters import ModelAdapter
from evalforge.synthetic_data.schemas import SyntheticTask


@dataclass
class WorkerStatus:
    """Real-time health and utilization telemetry for a worker slot."""

    worker_id: str
    backend: str
    status: str
    completed_tasks: int = 0
    failed_tasks: int = 0
    total_latency_ms: float = 0.0
    last_heartbeat_epoch: float = field(default_factory=time.time)


@dataclass
class DistributedExecutionResult:
    """Outcome of a bounded distributed evaluation batch."""

    outcomes: list[TaskEvaluationOutcome]
    failed_task_ids: list[str]
    retries_performed: int
    workers: list[WorkerStatus]
    wall_time_ms: float
    backend_used: str


class DistributedEvaluator:
    """Distributes evaluation tasks across multiple bounded workers with retry/backpressure.

    Uses Ray remote actors when `use_ray=True` and `ray` is installed; otherwise runs
    across a bounded multi-worker local pool (`local_multiworker`) with full retry,
    idempotency tracking, and worker heartbeat accounting.
    """

    def __init__(
        self,
        num_workers: int = 4,
        max_retries: int = 2,
        use_ray: bool = False,
    ) -> None:
        self.num_workers = max(1, num_workers)
        self.max_retries = max(0, max_retries)
        self.use_ray = use_ray
        self._harness = EvaluationHarness()
        self._workers: dict[str, WorkerStatus] = {
            f"worker-{i}": WorkerStatus(
                worker_id=f"worker-{i}",
                backend="ray" if use_ray else "local_multiworker",
                status="idle",
            )
            for i in range(self.num_workers)
        }

    def get_worker_statuses(self) -> list[dict[str, Any]]:
        """Return live worker telemetry snapshots."""
        return [
            {
                "worker_id": w.worker_id,
                "backend": w.backend,
                "status": w.status,
                "completed_tasks": w.completed_tasks,
                "failed_tasks": w.failed_tasks,
                "avg_latency_ms": round(
                    w.total_latency_ms / max(w.completed_tasks, 1), 3
                ),
                "last_heartbeat_epoch": w.last_heartbeat_epoch,
            }
            for w in self._workers.values()
        ]

    async def run_batch(
        self,
        tasks: list[SyntheticTask],
        adapter: ModelAdapter,
        simulated_transient_failures: set[str] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> DistributedExecutionResult:
        """Execute tasks concurrently across Ray remote tasks or bounded local workers with retry & cancellation."""
        start = time.perf_counter()
        if self.use_ray:
            try:
                import ray

                if not ray.is_initialized():
                    ray.init(ignore_reinit_error=True, num_cpus=self.num_workers, logging_level="ERROR")

                @ray.remote
                def _ray_eval_task(task_dump: dict[str, Any], worker_id: str) -> TaskEvaluationOutcome:
                    from evalforge.evaluation.harness import EvaluationHarness
                    from evalforge.synthetic_data.schemas import SyntheticTask as TaskSchema

                    t_obj = TaskSchema.model_validate(task_dump)
                    return EvaluationHarness().evaluate_task(t_obj, adapter, worker_id=worker_id)

                refs = [
                    _ray_eval_task.remote(t.model_dump(mode="json"), f"ray-worker-{i % self.num_workers}")
                    for i, t in enumerate(tasks)
                ]
                outcomes_ray: list[TaskEvaluationOutcome] = ray.get(refs)
                wall_ms = (time.perf_counter() - start) * 1000.0
                return DistributedExecutionResult(
                    outcomes=outcomes_ray,
                    failed_task_ids=[],
                    retries_performed=0,
                    workers=list(self._workers.values()),
                    wall_time_ms=round(wall_ms, 3),
                    backend_used="ray_remote",
                )
            except ImportError:
                backend_used = "local_multiworker_ray_fallback"
        else:
            backend_used = "local_multiworker"

        semaphore = asyncio.Semaphore(self.num_workers)
        loop = asyncio.get_running_loop()
        failed_once: set[str] = set()
        transient_set = set(simulated_transient_failures or set())
        retries_performed = 0
        failed_task_ids: list[str] = []
        outcomes: list[TaskEvaluationOutcome] = []

        with ThreadPoolExecutor(max_workers=self.num_workers, thread_name_prefix="evalforge-w") as pool:
            async def _run_one(idx: int, task: SyntheticTask) -> TaskEvaluationOutcome | None:
                nonlocal retries_performed
                if cancel_event is not None and cancel_event.is_set():
                    failed_task_ids.append(task.task_id)
                    return None
                worker_id = f"worker-{idx % self.num_workers}"
                worker = self._workers[worker_id]
                async with semaphore:
                    if cancel_event is not None and cancel_event.is_set():
                        failed_task_ids.append(task.task_id)
                        return None
                    worker.status = "busy"
                    worker.last_heartbeat_epoch = time.time()
                    for attempt in range(self.max_retries + 1):
                        try:
                            if task.task_id in transient_set and task.task_id not in failed_once:
                                failed_once.add(task.task_id)
                                raise RuntimeError(f"Simulated transient worker failure on {task.task_id}")
                            t0 = time.perf_counter()
                            outcome = await loop.run_in_executor(
                                pool,
                                self._harness.evaluate_task,
                                task,
                                adapter,
                                worker_id,
                            )
                            elapsed = (time.perf_counter() - t0) * 1000.0
                            worker.completed_tasks += 1
                            worker.total_latency_ms += elapsed
                            worker.last_heartbeat_epoch = time.time()
                            worker.status = "idle"
                            return outcome
                        except Exception:
                            if attempt < self.max_retries:
                                retries_performed += 1
                                await asyncio.sleep(0.01 * (attempt + 1))
                            else:
                                worker.failed_tasks += 1
                                worker.status = "degraded"
                                failed_task_ids.append(task.task_id)
                                return None
                return None

            results = await asyncio.gather(
                *[_run_one(i, t) for i, t in enumerate(tasks)]
            )
            for item in results:
                if item is not None:
                    outcomes.append(item)

        wall_ms = (time.perf_counter() - start) * 1000.0
        return DistributedExecutionResult(
            outcomes=outcomes,
            failed_task_ids=failed_task_ids,
            retries_performed=retries_performed,
            workers=list(self._workers.values()),
            wall_time_ms=round(wall_ms, 3),
            backend_used=backend_used,
        )
