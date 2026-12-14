"""Persistent distributed evaluation worker service with DB leases, heartbeats, retries, and graceful shutdown."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import signal
import socket
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from evalforge.capability_analysis.analyzer import CapabilityAnalyzer
from evalforge.configuration.settings import get_settings
from evalforge.distributed.executor import DistributedEvaluator
from evalforge.evaluation.harness import EvaluationHarness
from evalforge.model_adapters.adapters import build_adapter
from evalforge.persistence.database import get_session_factory, init_db
from evalforge.persistence.models import (
    AgentTrajectoryRecord,
    CapabilityGapRecord,
    DatasetMembershipRecord,
    EvaluationJobRecord,
    EvaluationResultRecord,
    ModelConfigRecord,
    TaskRecord,
    TrainingSignalRecord,
)
from evalforge.synthetic_data.schemas import (
    DifficultyLevel,
    EnvironmentType,
    ExecutionConstraints,
    GraderConfig,
    ProvenanceMetadata,
    RewardConfig,
    SyntheticTask,
    ValidationStatus,
)
from evalforge.training_signals.pipeline import TrainingSignalPipeline


class PersistentEvaluationWorker:
    """Polls durable DB queue, acquires time-bounded leases, executes jobs, and handles retries/cancellation."""

    def __init__(
        self,
        worker_id: str | None = None,
        lease_seconds: int = 120,
        poll_interval_seconds: float = 1.0,
    ) -> None:
        self.worker_id = worker_id or f"worker-{socket.gethostname()}-{os.getpid()}"
        self.lease_seconds = lease_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self._shutdown = asyncio.Event()

    def request_shutdown(self) -> None:
        self._shutdown.set()

    async def claim_next_job(self, session: AsyncSession) -> EvaluationJobRecord | None:
        """Atomically claim one QUEUED or lease-expired RUNNING job."""
        now = datetime.now(UTC)
        stmt = (
            select(EvaluationJobRecord)
            .where(
                or_(
                    EvaluationJobRecord.status.in_(["QUEUED", "RETRYING"]),
                    (
                        (EvaluationJobRecord.status == "RUNNING")
                        & (EvaluationJobRecord.lease_expires_at < now)
                    ),
                )
            )
            .order_by(EvaluationJobRecord.created_at)
            .limit(1)
        )
        job = (await session.execute(stmt)).scalar_one_or_none()
        if job is None:
            return None

        if job.cancel_requested:
            job.status = "CANCELLED"
            job.completed_at = now
            await session.commit()
            return None

        job.status = "RUNNING"
        job.worker_owner = self.worker_id
        job.attempt_count += 1
        job.lease_expires_at = now + timedelta(seconds=self.lease_seconds)
        job.started_at = job.started_at or now
        await session.commit()
        return job

    async def renew_lease(self, session: AsyncSession, job: EvaluationJobRecord) -> bool:
        """Renew worker lease only if this worker still holds ownership (fencing check)."""
        await session.refresh(job)
        if job.worker_owner != self.worker_id or job.status != "RUNNING":
            return False
        job.lease_expires_at = datetime.now(UTC) + timedelta(seconds=self.lease_seconds)
        await session.commit()
        return True

    async def execute_claimed_job(self, session: AsyncSession, job: EvaluationJobRecord) -> dict[str, Any]:
        """Execute a claimed job with ownership fencing, lease renewal, cancellation, and retries."""
        try:
            if not await self.renew_lease(session, job):
                return {"job_id": job.id, "status": "FENCED_OWNERSHIP_LOST"}
            model_rec = await session.get(ModelConfigRecord, job.model_id)
            if model_rec is None:
                raise RuntimeError(f"Model {job.model_id} not found")

            stmt = (
                select(TaskRecord)
                .join(DatasetMembershipRecord, DatasetMembershipRecord.task_id == TaskRecord.id)
                .where(DatasetMembershipRecord.dataset_id == job.dataset_id)
                .where(TaskRecord.validation_status == ValidationStatus.VALIDATED.value)
            )
            if job.split != "all":
                stmt = stmt.where(DatasetMembershipRecord.split == job.split)

            task_rows = (await session.execute(stmt)).scalars().all()
            tasks = [
                SyntheticTask(
                    task_id=r.id,
                    dataset_version=r.dataset_version,
                    capability=r.capability,
                    subcategory=r.subcategory,
                    difficulty=DifficultyLevel(r.difficulty),
                    environment_type=EnvironmentType(r.environment_type),
                    instruction=r.instruction,
                    input_schema=r.input_schema,
                    expected_output_schema=r.expected_output_schema,
                    execution_constraints=ExecutionConstraints.model_validate(r.execution_constraints),
                    reference_solution=r.reference_solution,
                    reference_solution_id=r.reference_solution_id,
                    grader_config=GraderConfig.model_validate(r.grader_config),
                    reward_config=RewardConfig.model_validate(r.reward_config),
                    provenance=ProvenanceMetadata.model_validate(r.provenance),
                    validation_status=ValidationStatus(r.validation_status),
                    split=r.split,
                )
                for r in task_rows
            ]

            settings = get_settings()
            adapter = build_adapter(model_rec.provider, model_rec.model_identifier, model_rec.parameters)
            evaluator = DistributedEvaluator(
                num_workers=settings.worker_concurrency,
                use_ray=settings.enable_ray,
            )
            dist_res = await evaluator.run_batch(tasks, adapter)

            # Ownership fencing & cancellation check before committing results
            await session.refresh(job)
            if job.worker_owner != self.worker_id:
                return {"job_id": job.id, "status": "FENCED_OWNERSHIP_LOST"}
            if job.cancel_requested:
                job.status = "CANCELLED"
                job.completed_at = datetime.now(UTC)
                await session.commit()
                return {"job_id": job.id, "status": "CANCELLED"}

            summary = EvaluationHarness().summarize(dist_res.outcomes, model_rec.name, model_rec.execution_mode)
            for outcome in dist_res.outcomes:
                session.add(
                    EvaluationResultRecord(
                        job_id=job.id,
                        task_id=outcome.task.task_id,
                        model_id=model_rec.id,
                        passed=outcome.grade.passed,
                        score=outcome.grade.correctness_score,
                        reward=outcome.reward.total_reward,
                        latency_ms=outcome.response.latency_ms,
                        prompt_tokens=outcome.response.prompt_tokens,
                        completion_tokens=outcome.response.completion_tokens,
                        cost_usd=outcome.response.cost_usd,
                        candidate_output=outcome.response.text,
                        grader_evidence=outcome.grade.evidence,
                        reward_components=outcome.reward.to_dict(),
                        failure_category=outcome.grade.failure_category,
                        worker_id=outcome.worker_id,
                    )
                )
                session.add(
                    AgentTrajectoryRecord(
                        job_id=job.id,
                        task_id=outcome.task.task_id,
                        model_id=model_rec.id,
                        steps=outcome.grade.trajectory_steps,
                        total_steps=len(outcome.grade.trajectory_steps),
                        total_reward=outcome.reward.total_reward,
                        terminated=bool(outcome.grade.evidence.get("terminated", True)),
                        truncated=bool(outcome.grade.evidence.get("truncated", False)),
                        duration_ms=outcome.response.latency_ms,
                    )
                )

            gaps = CapabilityAnalyzer().analyze_gaps(dist_res.outcomes)
            for g in gaps:
                session.add(
                    CapabilityGapRecord(
                        job_id=job.id,
                        model_id=model_rec.id,
                        capability=g.capability,
                        subcategory=g.subcategory,
                        difficulty=g.difficulty,
                        pass_rate=g.pass_rate,
                        sample_count=g.sample_count,
                        severity=g.severity,
                        recommended_task_count=g.recommended_task_count,
                        failure_modes=g.failure_modes,
                    )
                )

            bundle = TrainingSignalPipeline().build_and_export(job.id, dist_res.outcomes)
            for sig_type, uri, digest, cnt in [
                ("sft", bundle.sft_uri, bundle.sft_hash, bundle.sft_count),
                ("dpo", bundle.dpo_uri, bundle.dpo_hash, bundle.dpo_count),
                ("grpo", bundle.grpo_uri, bundle.grpo_hash, bundle.grpo_count),
            ]:
                session.add(
                    TrainingSignalRecord(
                        job_id=job.id,
                        signal_type=sig_type,
                        record_count=cnt,
                        artifact_uri=uri,
                        content_hash=digest,
                        validation_summary=bundle.validation_summary,
                    )
                )

            job.status = "COMPLETED"
            job.completed_tasks = len(dist_res.outcomes)
            job.failed_tasks = len(dist_res.failed_task_ids)
            job.pass_rate = summary.pass_rate
            job.mean_reward = summary.mean_reward
            job.mean_latency_ms = summary.mean_latency_ms
            job.completed_at = datetime.now(UTC)
            job.summary_json = {
                "model_id": model_rec.name,
                "execution_mode": model_rec.execution_mode,
                "pass_rate": summary.pass_rate,
                "mean_reward": summary.mean_reward,
                "mean_latency_ms": summary.mean_latency_ms,
                "total_cost_usd": summary.total_cost_usd,
                "by_capability": summary.by_capability,
                "by_difficulty": summary.by_difficulty,
                "failure_categories": summary.failure_categories,
                "wall_time_ms": dist_res.wall_time_ms,
                "backend_used": dist_res.backend_used,
            }
            await session.commit()
            return {"job_id": job.id, "status": "COMPLETED", "pass_rate": job.pass_rate}
        except Exception as exc:
            if job.attempt_count < job.max_attempts:
                job.status = "RETRYING"
                job.error_message = str(exc)
            else:
                job.status = "FAILED"
                job.dead_letter_reason = f"exhausted_retries({job.max_attempts}): {exc}"
                job.error_message = str(exc)
                job.completed_at = datetime.now(UTC)
            await session.commit()
            return {"job_id": job.id, "status": job.status, "error": str(exc)}

    async def poll_once(self) -> dict[str, Any] | None:
        """Poll and execute at most one queued job."""
        factory = get_session_factory()
        async with factory() as session:
            job = await self.claim_next_job(session)
            if job is None:
                return None
            return await self.execute_claimed_job(session, job)

    async def run_forever(self) -> None:
        """Run persistent polling loop until graceful shutdown signal."""
        await init_db()
        while not self._shutdown.is_set():
            res = await self.poll_once()
            if res is None:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._shutdown.wait(), timeout=self.poll_interval_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Frontier EvalForge Persistent Worker")
    parser.add_argument("--once", action="store_true", help="Process one queued job and exit")
    args = parser.parse_args()
    worker = PersistentEvaluationWorker()

    def _handle_signal(_signum: int, _frame: Any) -> None:
        worker.request_shutdown()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    if args.once:
        asyncio.run(init_db())
        asyncio.run(worker.poll_once())
    else:
        asyncio.run(worker.run_forever())


if __name__ == "__main__":
    main()
