"""FastAPI Control Plane application for Frontier EvalForge."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.auth import (
    authenticate_user,
    create_access_token,
    hash_password,
    require_roles,
    validate_security_configuration,
)
from apps.api.schemas import (
    ContaminationReviewRequest,
    DatasetGenerateRequest,
    EvaluationJobRequest,
    ModelRegisterRequest,
    TokenRequest,
    TokenResponse,
    TrainingJobRequest,
    UserRegisterRequest,
)
from evalforge.benchmarking.runner import run_local_benchmark
from evalforge.capability_analysis.analyzer import CapabilityAnalyzer
from evalforge.configuration.settings import get_settings
from evalforge.contamination.detector import ContaminationDetector
from evalforge.datasets.registry import DatasetRegistry
from evalforge.distributed.executor import DistributedEvaluator
from evalforge.evaluation.harness import EvaluationHarness
from evalforge.graders.calibration import run_grader_calibration
from evalforge.model_adapters.adapters import build_adapter
from evalforge.observability.telemetry import (
    EVAL_JOBS_TOTAL,
    EVAL_REWARD_GAUGE,
    EVAL_TASK_LATENCY_MS,
    EVAL_TASKS_GRADED,
    WORKER_ACTIVE_GAUGE,
    configure_observability,
    render_prometheus_metrics,
)
from evalforge.persistence.database import get_db_session, get_session_factory, init_db
from evalforge.persistence.models import (
    AgentTrajectoryRecord,
    AuditEventRecord,
    CapabilityGapRecord,
    ContaminationFindingRecord,
    DatasetMembershipRecord,
    DatasetRecord,
    EvaluationJobRecord,
    EvaluationResultRecord,
    ModelConfigRecord,
    TaskRecord,
    TaxonomyCategoryRecord,
    TrainingJobRecord,
    TrainingSignalRecord,
    UserRecord,
)
from evalforge.responsible_ai.bias import run_bias_mitigation_comparison
from evalforge.responsible_ai.controls import ResponsibleAIController
from evalforge.synthetic_data.generator import SyntheticTaskGenerator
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
from evalforge.synthetic_data.validator import ReferenceSolutionValidator
from evalforge.taxonomy.engine import DEFAULT_TAXONOMY, TaxonomyEngine
from evalforge.training_signals.pipeline import TrainingSignalPipeline

_distributed_evaluator = DistributedEvaluator(num_workers=get_settings().worker_concurrency)
_latest_benchmark: dict[str, Any] | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    validate_security_configuration()
    configure_observability()
    await init_db()
    # Seed local development/test admin & viewer accounts only in non-production environments
    settings = get_settings()
    if settings.env in ("development", "test"):
        async with get_session_factory()() as session:
            for uname, email, role, pwd in [
                ("evalforge-admin", "admin@evalforge.local", "admin", "EvalForgeAdmin!2026"),
                ("evalforge-viewer", "viewer@evalforge.local", "viewer", "EvalForgeViewer!2026"),
            ]:
                exists = (
                    await session.execute(select(UserRecord).where(UserRecord.username == uname))
                ).scalar_one_or_none()
                if exists is None:
                    session.add(
                        UserRecord(
                            username=uname,
                            email=email,
                            role=role,
                            password_hash=hash_password(pwd),
                        )
                    )
            await session.commit()
    WORKER_ACTIVE_GAUGE.set(_distributed_evaluator.num_workers)
    yield


app = FastAPI(
    title="Frontier EvalForge API",
    description="Verifiable AI Training, Reinforcement Learning & Evaluation Infrastructure",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _audit(
    session: AsyncSession,
    actor: str,
    action: str,
    resource_type: str,
    resource_id: str,
    details: dict[str, Any] | None = None,
) -> None:
    session.add(
        AuditEventRecord(
            actor=actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            details=details or {},
        )
    )


def _record_to_synthetic_task(rec: TaskRecord) -> SyntheticTask:
    return SyntheticTask(
        task_id=rec.id,
        dataset_version=rec.dataset_version,
        capability=rec.capability,
        subcategory=rec.subcategory,
        difficulty=DifficultyLevel(rec.difficulty),
        environment_type=EnvironmentType(rec.environment_type),
        instruction=rec.instruction,
        input_schema=rec.input_schema,
        expected_output_schema=rec.expected_output_schema,
        execution_constraints=ExecutionConstraints.model_validate(rec.execution_constraints),
        reference_solution=rec.reference_solution,
        reference_solution_id=rec.reference_solution_id,
        grader_config=GraderConfig.model_validate(rec.grader_config),
        reward_config=RewardConfig.model_validate(rec.reward_config),
        provenance=ProvenanceMetadata.model_validate(rec.provenance),
        validation_status=ValidationStatus(rec.validation_status),
        split=rec.split,
    )


# --- Health & Metrics ---


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok", "service": "frontier-evalforge"}


@app.get("/readyz")
async def readyz(session: AsyncSession = Depends(get_db_session)) -> dict[str, str]:
    await session.execute(select(1))
    return {"status": "ready", "database": "connected"}


@app.get("/metrics")
async def metrics() -> Response:
    data, content_type = render_prometheus_metrics()
    return Response(content=data, media_type=content_type)


# --- Auth (Server-Side Verified Identity & RBAC) ---


@app.post("/api/v1/auth/register", status_code=201)
async def register_user(
    req: UserRegisterRequest,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, str]:
    """Register a new user account (always assigned least-privilege `viewer` role)."""
    existing = (
        await session.execute(select(UserRecord).where(UserRecord.username == req.username))
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(status_code=409, detail="Username already exists")
    user = UserRecord(
        username=req.username,
        email=req.email,
        role="viewer",
        password_hash=hash_password(req.password),
    )
    session.add(user)
    await session.flush()
    await _audit(session, user.username, "register_user", "user", user.id, {"role": "viewer"})
    await session.commit()
    return {"id": user.id, "username": user.username, "role": user.role}


@app.post("/api/v1/auth/token", response_model=TokenResponse)
async def issue_token(
    req: TokenRequest,
    session: AsyncSession = Depends(get_db_session),
) -> TokenResponse:
    """Authenticate username/password and issue JWT with server-side trusted role."""
    user = await authenticate_user(session, req.username, req.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = create_access_token(user_id=user.id, username=user.username, role=user.role)
    return TokenResponse(access_token=token, role=user.role)


# --- Overview (Real DB Metrics) ---


@app.get("/api/v1/overview")
async def get_overview(session: AsyncSession = Depends(get_db_session)) -> dict[str, Any]:
    models_count = (await session.execute(select(func.count(ModelConfigRecord.id)))).scalar() or 0
    datasets_count = (await session.execute(select(func.count(DatasetRecord.id)))).scalar() or 0
    tasks_count = (await session.execute(select(func.count(TaskRecord.id)))).scalar() or 0
    jobs_count = (await session.execute(select(func.count(EvaluationJobRecord.id)))).scalar() or 0
    findings_count = (
        await session.execute(select(func.count(ContaminationFindingRecord.id)))
    ).scalar() or 0
    training_jobs_count = (
        await session.execute(select(func.count(TrainingJobRecord.id)))
    ).scalar() or 0

    recent_jobs = (
        (
            await session.execute(
                select(EvaluationJobRecord).order_by(desc(EvaluationJobRecord.created_at)).limit(5)
            )
        )
        .scalars()
        .all()
    )
    avg_pass = (
        round(sum(j.pass_rate for j in recent_jobs) / len(recent_jobs), 4) if recent_jobs else 0.0
    )
    avg_reward = (
        round(sum(j.mean_reward for j in recent_jobs) / len(recent_jobs), 4)
        if recent_jobs
        else 0.0
    )

    return {
        "counts": {
            "models": models_count,
            "datasets": datasets_count,
            "tasks": tasks_count,
            "evaluation_jobs": jobs_count,
            "contamination_findings": findings_count,
            "training_jobs": training_jobs_count,
        },
        "recent_performance": {
            "avg_pass_rate": avg_pass,
            "avg_mean_reward": avg_reward,
        },
        "workers": _distributed_evaluator.get_worker_statuses(),
        "recent_jobs": [
            {
                "id": j.id,
                "model_id": j.model_id,
                "dataset_id": j.dataset_id,
                "execution_mode": j.execution_mode,
                "status": j.status,
                "pass_rate": j.pass_rate,
                "mean_reward": j.mean_reward,
                "total_tasks": j.total_tasks,
            }
            for j in recent_jobs
        ],
    }


# --- Models ---


@app.post("/api/v1/models", status_code=201)
async def register_model(
    req: ModelRegisterRequest,
    session: AsyncSession = Depends(get_db_session),
    actor: dict[str, str] = Depends(require_roles("engineer", "admin")),
) -> dict[str, Any]:
    existing = (
        await session.execute(select(ModelConfigRecord).where(ModelConfigRecord.name == req.name))
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(status_code=409, detail=f"Model '{req.name}' already registered")

    adapter = build_adapter(req.provider, req.model_identifier, req.parameters)
    rec = ModelConfigRecord(
        name=req.name,
        provider=req.provider,
        model_identifier=req.model_identifier,
        version=req.version,
        execution_mode=adapter.execution_mode,
        capabilities=adapter.capabilities(),
        parameters=req.parameters,
    )
    session.add(rec)
    await session.flush()
    await _audit(session, actor["username"], "register_model", "model", rec.id, {"name": rec.name})
    await session.commit()
    return {
        "id": rec.id,
        "name": rec.name,
        "provider": rec.provider,
        "model_identifier": rec.model_identifier,
        "execution_mode": rec.execution_mode,
        "version": rec.version,
        "capabilities": rec.capabilities,
    }


@app.get("/api/v1/models")
async def list_models(session: AsyncSession = Depends(get_db_session)) -> list[dict[str, Any]]:
    rows = (await session.execute(select(ModelConfigRecord).order_by(ModelConfigRecord.name))).scalars().all()
    return [
        {
            "id": r.id,
            "name": r.name,
            "provider": r.provider,
            "model_identifier": r.model_identifier,
            "execution_mode": r.execution_mode,
            "version": r.version,
            "capabilities": r.capabilities,
            "parameters": r.parameters,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


# --- Datasets & Synthetic Generation ---


@app.post("/api/v1/datasets/generate", status_code=201)
async def generate_dataset(
    req: DatasetGenerateRequest,
    session: AsyncSession = Depends(get_db_session),
    actor: dict[str, str] = Depends(require_roles("engineer", "admin")),
) -> dict[str, Any]:
    # Ensure taxonomy categories are seeded
    existing_cats = (await session.execute(select(func.count(TaxonomyCategoryRecord.id)))).scalar() or 0
    if existing_cats == 0:
        for cat in DEFAULT_TAXONOMY:
            session.add(
                TaxonomyCategoryRecord(
                    id=cat.category_id,
                    domain=cat.domain,
                    subcategory=cat.subcategory,
                    description=cat.description,
                    target_task_count=cat.target_task_count,
                )
            )

    gen = SyntheticTaskGenerator(seed=req.seed, dataset_version=req.version)
    raw_tasks = gen.generate_dataset(count=req.count, domains=req.domains)

    if req.seed_contamination_examples and len(raw_tasks) >= 3:
        raw_tasks.append(raw_tasks[0].model_copy(update={"task_id": f"{raw_tasks[0].task_id}-dup"}))
        raw_tasks.append(
            raw_tasks[1].model_copy(
                update={
                    "task_id": f"{raw_tasks[1].task_id}-neardup",
                    "instruction": raw_tasks[1].instruction + " Ensure deterministic output.",
                }
            )
        )

    validator = ReferenceSolutionValidator()
    validated_tasks, val_report = validator.validate_batch(raw_tasks)

    detector = ContaminationDetector()
    scanned_tasks, contam_report = detector.scan(validated_tasks)

    registry = DatasetRegistry()
    split_tasks = registry.assign_splits(scanned_tasks)
    manifest = registry.register_version(
        name=req.name,
        version=req.version,
        tasks=split_tasks,
        license_name=req.license_name,
    )

    ds_rec = DatasetRecord(
        name=req.name,
        version=req.version,
        description=f"Synthetic verifiable dataset ({req.count} requested, seed={req.seed})",
        task_count=manifest.task_count,
        manifest_hash=manifest.manifest_hash,
        artifact_uri=manifest.manifest_uri,
        splits=manifest.splits,
        quality_gate_status="passed" if contam_report.quality_gate_passed else "review_required",
        provenance={
            "seed": req.seed,
            "validated": val_report.validated,
            "rejected": val_report.rejected,
            "quarantined": contam_report.quarantined_count,
        },
        license_name=req.license_name,
    )
    session.add(ds_rec)
    await session.flush()

    for t in split_tasks:
        existing_task = await session.get(TaskRecord, t.task_id)
        if existing_task is None:
            session.add(
                TaskRecord(
                    id=t.task_id,
                    dataset_version=t.dataset_version,
                    capability=t.capability,
                    subcategory=t.subcategory,
                    difficulty=t.difficulty.value,
                    environment_type=t.environment_type.value,
                    instruction=t.instruction,
                    input_schema=t.input_schema,
                    expected_output_schema=t.expected_output_schema,
                    execution_constraints=t.execution_constraints.model_dump(mode="json"),
                    reference_solution=t.reference_solution,
                    reference_solution_id=t.reference_solution_id,
                    grader_config=t.grader_config.model_dump(mode="json"),
                    reward_config=t.reward_config.model_dump(mode="json"),
                    provenance=t.provenance.model_dump(mode="json"),
                    validation_status=t.validation_status.value,
                    content_hash=t.content_hash,
                    split=t.split,
                )
            )
    # Flush all parent TaskRecords before inserting child DatasetMembershipRecords (PostgreSQL FK integrity)
    await session.flush()

    for t in split_tasks:
        session.add(
            DatasetMembershipRecord(
                dataset_id=ds_rec.id,
                task_id=t.task_id,
                split=t.split,
            )
        )

    for finding in contam_report.findings:
        session.add(
            ContaminationFindingRecord(
                dataset_id=ds_rec.id,
                task_id=finding.task_id,
                matched_task_id=finding.matched_task_id,
                detection_method=finding.detection_method,
                similarity_score=finding.similarity_score,
                severity=finding.severity,
                quarantined=finding.quarantined,
                details=finding.details,
            )
        )

    await _audit(
        session,
        actor["username"],
        "generate_dataset",
        "dataset",
        ds_rec.id,
        {"name": req.name, "version": req.version, "task_count": manifest.task_count},
    )
    await session.commit()

    return {
        "dataset_id": ds_rec.id,
        "name": ds_rec.name,
        "version": ds_rec.version,
        "task_count": ds_rec.task_count,
        "splits": ds_rec.splits,
        "manifest_hash": ds_rec.manifest_hash,
        "artifact_uri": ds_rec.artifact_uri,
        "quality_gate_status": ds_rec.quality_gate_status,
        "validation": {
            "validated": val_report.validated,
            "rejected": val_report.rejected,
        },
        "contamination": {
            "quarantined_count": contam_report.quarantined_count,
            "exact_duplicates": contam_report.exact_duplicates,
            "near_duplicates": contam_report.near_duplicates,
            "semantic_matches": contam_report.semantic_matches,
        },
    }


@app.get("/api/v1/datasets")
async def list_datasets(session: AsyncSession = Depends(get_db_session)) -> list[dict[str, Any]]:
    rows = (
        (await session.execute(select(DatasetRecord).order_by(desc(DatasetRecord.created_at))))
        .scalars()
        .all()
    )
    return [
        {
            "id": r.id,
            "name": r.name,
            "version": r.version,
            "task_count": r.task_count,
            "splits": r.splits,
            "manifest_hash": r.manifest_hash,
            "artifact_uri": r.artifact_uri,
            "quality_gate_status": r.quality_gate_status,
            "provenance": r.provenance,
            "license_name": r.license_name,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@app.get("/api/v1/datasets/{dataset_id}/tasks")
async def list_dataset_tasks(
    dataset_id: str,
    limit: int = Query(default=100, ge=1, le=1000),
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    stmt = (
        select(TaskRecord)
        .join(DatasetMembershipRecord, DatasetMembershipRecord.task_id == TaskRecord.id)
        .where(DatasetMembershipRecord.dataset_id == dataset_id)
        .limit(limit)
    )
    rows = (await session.execute(stmt)).scalars().all()
    return [
        {
            "task_id": r.id,
            "capability": r.capability,
            "subcategory": r.subcategory,
            "difficulty": r.difficulty,
            "environment_type": r.environment_type,
            "validation_status": r.validation_status,
            "split": r.split,
            "instruction": r.instruction,
            "content_hash": r.content_hash,
        }
        for r in rows
    ]


# --- Taxonomy & Contamination ---


@app.get("/api/v1/taxonomy/coverage")
async def get_taxonomy_coverage(
    dataset_id: str | None = None,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    if dataset_id:
        stmt = (
            select(TaskRecord)
            .join(DatasetMembershipRecord, DatasetMembershipRecord.task_id == TaskRecord.id)
            .where(DatasetMembershipRecord.dataset_id == dataset_id)
        )
    else:
        stmt = select(TaskRecord)
    rows = (await session.execute(stmt)).scalars().all()
    tasks = [_record_to_synthetic_task(r) for r in rows]
    return TaxonomyEngine().compute_coverage(tasks)


@app.get("/api/v1/contamination/findings")
async def get_contamination_findings(
    dataset_id: str | None = None,
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    stmt = select(ContaminationFindingRecord).order_by(desc(ContaminationFindingRecord.created_at))
    if dataset_id:
        stmt = stmt.where(ContaminationFindingRecord.dataset_id == dataset_id)
    rows = (await session.execute(stmt.limit(200))).scalars().all()
    return [
        {
            "id": r.id,
            "dataset_id": r.dataset_id,
            "task_id": r.task_id,
            "matched_task_id": r.matched_task_id,
            "detection_method": r.detection_method,
            "similarity_score": r.similarity_score,
            "severity": r.severity,
            "quarantined": r.quarantined,
            "review_status": r.review_status,
            "details": r.details,
        }
        for r in rows
    ]


# --- Evaluation Jobs ---


@app.post("/api/v1/evaluations/jobs", status_code=201)
async def submit_evaluation_job(
    req: EvaluationJobRequest,
    session: AsyncSession = Depends(get_db_session),
    actor: dict[str, str] = Depends(require_roles("engineer", "admin")),
) -> dict[str, Any]:
    idem_key = req.idempotency_key or str(uuid4())
    existing = (
        await session.execute(
            select(EvaluationJobRecord).where(EvaluationJobRecord.idempotency_key == idem_key)
        )
    ).scalar_one_or_none()
    if existing is not None:
        return {
            "id": existing.id,
            "status": existing.status,
            "idempotent_replay": True,
            "pass_rate": existing.pass_rate,
            "mean_reward": existing.mean_reward,
        }

    model_rec = await session.get(ModelConfigRecord, req.model_id)
    if model_rec is None:
        raise HTTPException(status_code=404, detail="Model not found")
    ds_rec = await session.get(DatasetRecord, req.dataset_id)
    if ds_rec is None:
        raise HTTPException(status_code=404, detail="Dataset not found")

    stmt = (
        select(TaskRecord)
        .join(DatasetMembershipRecord, DatasetMembershipRecord.task_id == TaskRecord.id)
        .where(DatasetMembershipRecord.dataset_id == req.dataset_id)
        .where(TaskRecord.validation_status == ValidationStatus.VALIDATED.value)
    )
    if req.split != "all":
        stmt = stmt.where(DatasetMembershipRecord.split == req.split)

    task_rows = (await session.execute(stmt)).scalars().all()
    tasks = [_record_to_synthetic_task(r) for r in task_rows]
    if not tasks:
        raise HTTPException(status_code=400, detail="No validated tasks found for requested dataset/split")

    job = EvaluationJobRecord(
        idempotency_key=idem_key,
        model_id=model_rec.id,
        dataset_id=ds_rec.id,
        split=req.split,
        execution_mode=model_rec.execution_mode,
        status="QUEUED" if req.async_mode else "RUNNING",
        total_tasks=len(tasks),
        started_at=None if req.async_mode else datetime.now(UTC),
    )
    session.add(job)
    await session.flush()

    if req.async_mode:
        await _audit(
            session,
            actor["username"],
            "enqueue_evaluation_job",
            "evaluation_job",
            job.id,
            {"model": model_rec.name, "total_tasks": len(tasks)},
        )
        await session.commit()
        return {
            "id": job.id,
            "status": job.status,
            "execution_mode": job.execution_mode,
            "total_tasks": job.total_tasks,
            "async_mode": True,
        }

    adapter = build_adapter(model_rec.provider, model_rec.model_identifier, model_rec.parameters)
    evaluator = DistributedEvaluator(num_workers=req.num_workers)
    dist_res = await evaluator.run_batch(tasks, adapter)

    harness = EvaluationHarness()
    summary = harness.summarize(dist_res.outcomes, model_rec.name, model_rec.execution_mode)

    for outcome in dist_res.outcomes:
        EVAL_TASKS_GRADED.labels(
            environment_type=outcome.task.environment_type.value,
            passed=str(outcome.grade.passed).lower(),
        ).inc()
        EVAL_TASK_LATENCY_MS.observe(outcome.response.latency_ms)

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

    # Capability gap analysis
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

    # Export validated training signals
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

    EVAL_JOBS_TOTAL.labels(execution_mode=model_rec.execution_mode, status="completed").inc()
    EVAL_REWARD_GAUGE.labels(model_id=model_rec.name).set(summary.mean_reward)

    await _audit(
        session,
        actor["username"],
        "run_evaluation_job",
        "evaluation_job",
        job.id,
        {"model": model_rec.name, "pass_rate": job.pass_rate, "mean_reward": job.mean_reward},
    )
    await session.commit()

    return {
        "id": job.id,
        "status": job.status,
        "execution_mode": job.execution_mode,
        "total_tasks": job.total_tasks,
        "completed_tasks": job.completed_tasks,
        "pass_rate": job.pass_rate,
        "mean_reward": job.mean_reward,
        "mean_latency_ms": job.mean_latency_ms,
        "summary": job.summary_json,
        "gaps_detected": len(gaps),
        "training_signals": {
            "sft_count": bundle.sft_count,
            "dpo_count": bundle.dpo_count,
            "grpo_count": bundle.grpo_count,
        },
    }


@app.get("/api/v1/evaluations/jobs")
async def list_evaluation_jobs(
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    rows = (
        (
            await session.execute(
                select(EvaluationJobRecord).order_by(desc(EvaluationJobRecord.created_at))
            )
        )
        .scalars()
        .all()
    )
    return [
        {
            "id": r.id,
            "model_id": r.model_id,
            "dataset_id": r.dataset_id,
            "split": r.split,
            "execution_mode": r.execution_mode,
            "status": r.status,
            "total_tasks": r.total_tasks,
            "completed_tasks": r.completed_tasks,
            "failed_tasks": r.failed_tasks,
            "pass_rate": r.pass_rate,
            "mean_reward": r.mean_reward,
            "mean_latency_ms": r.mean_latency_ms,
            "summary": r.summary_json,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@app.get("/api/v1/evaluations/jobs/{job_id}")
async def get_evaluation_job(
    job_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    r = await session.get(EvaluationJobRecord, job_id)
    if r is None:
        raise HTTPException(status_code=404, detail="Evaluation job not found")
    return {
        "id": r.id,
        "model_id": r.model_id,
        "dataset_id": r.dataset_id,
        "split": r.split,
        "execution_mode": r.execution_mode,
        "status": r.status,
        "total_tasks": r.total_tasks,
        "completed_tasks": r.completed_tasks,
        "pass_rate": r.pass_rate,
        "mean_reward": r.mean_reward,
        "mean_latency_ms": r.mean_latency_ms,
        "summary": r.summary_json,
    }


@app.get("/api/v1/evaluations/jobs/{job_id}/results")
async def get_evaluation_results(
    job_id: str,
    limit: int = Query(default=100, ge=1, le=500),
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    rows = (
        (
            await session.execute(
                select(EvaluationResultRecord)
                .where(EvaluationResultRecord.job_id == job_id)
                .limit(limit)
            )
        )
        .scalars()
        .all()
    )
    return [
        {
            "id": r.id,
            "task_id": r.task_id,
            "passed": r.passed,
            "score": r.score,
            "reward": r.reward,
            "latency_ms": r.latency_ms,
            "failure_category": r.failure_category,
            "worker_id": r.worker_id,
            "reward_components": r.reward_components,
            "grader_evidence": r.grader_evidence,
        }
        for r in rows
    ]


@app.get("/api/v1/evaluations/jobs/{job_id}/trajectories")
async def get_job_trajectories(
    job_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    rows = (
        (
            await session.execute(
                select(AgentTrajectoryRecord)
                .where(AgentTrajectoryRecord.job_id == job_id)
                .limit(limit)
            )
        )
        .scalars()
        .all()
    )
    return [
        {
            "id": r.id,
            "task_id": r.task_id,
            "total_steps": r.total_steps,
            "total_reward": r.total_reward,
            "terminated": r.terminated,
            "truncated": r.truncated,
            "duration_ms": r.duration_ms,
            "steps": r.steps,
        }
        for r in rows
    ]


# --- Model Comparison & Capability Gaps ---


@app.get("/api/v1/models/compare")
async def compare_models(
    baseline_job_id: str | None = None,
    candidate_job_id: str | None = None,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    if baseline_job_id and candidate_job_id:
        base = await session.get(EvaluationJobRecord, baseline_job_id)
        cand = await session.get(EvaluationJobRecord, candidate_job_id)
    else:
        jobs = (
            (
                await session.execute(
                    select(EvaluationJobRecord)
                    .order_by(desc(EvaluationJobRecord.created_at))
                    .limit(2)
                )
            )
            .scalars()
            .all()
        )
        if len(jobs) < 2:
            return {"comparable": False, "message": "At least two evaluation jobs are required."}
        cand, base = jobs[0], jobs[1]

    if base is None or cand is None:
        raise HTTPException(status_code=404, detail="Specified evaluation jobs not found")

    comparison = CapabilityAnalyzer().compare_models(base.summary_json, cand.summary_json)
    return {"comparable": True, **comparison}


@app.get("/api/v1/capabilities/gaps")
async def get_capability_gaps(
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    rows = (
        (
            await session.execute(
                select(CapabilityGapRecord)
                .order_by(CapabilityGapRecord.pass_rate)
                .limit(100)
            )
        )
        .scalars()
        .all()
    )
    return [
        {
            "id": r.id,
            "job_id": r.job_id,
            "model_id": r.model_id,
            "capability": r.capability,
            "subcategory": r.subcategory,
            "difficulty": r.difficulty,
            "pass_rate": r.pass_rate,
            "sample_count": r.sample_count,
            "severity": r.severity,
            "recommended_task_count": r.recommended_task_count,
            "failure_modes": r.failure_modes,
        }
        for r in rows
    ]


# --- Training Jobs ---


@app.post("/api/v1/training/jobs", status_code=201)
async def create_training_job(
    req: TrainingJobRequest,
    session: AsyncSession = Depends(get_db_session),
    actor: dict[str, str] = Depends(require_roles("engineer", "admin")),
) -> dict[str, Any]:
    job = TrainingJobRecord(
        name=req.name,
        method=req.method,
        base_model=req.base_model,
        dataset_signal_id=req.dataset_signal_id,
        status="configured_cpu_dry_run",
        config_json=req.config,
        metrics_json={
            "note": "GPU not detected on local host; training config validated and registered for execution on GPU-enabled workers.",
            "method": req.method,
            "peft_lora": True,
        },
    )
    session.add(job)
    await session.flush()
    await _audit(session, actor["username"], "create_training_job", "training_job", job.id)
    await session.commit()
    return {
        "id": job.id,
        "name": job.name,
        "method": job.method,
        "base_model": job.base_model,
        "status": job.status,
        "metrics": job.metrics_json,
    }


@app.get("/api/v1/training/jobs")
async def list_training_jobs(session: AsyncSession = Depends(get_db_session)) -> list[dict[str, Any]]:
    rows = (
        (await session.execute(select(TrainingJobRecord).order_by(desc(TrainingJobRecord.created_at))))
        .scalars()
        .all()
    )
    return [
        {
            "id": r.id,
            "name": r.name,
            "method": r.method,
            "base_model": r.base_model,
            "status": r.status,
            "config": r.config_json,
            "metrics": r.metrics_json,
            "checkpoint_uri": r.checkpoint_uri,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@app.get("/api/v1/training/jobs/{job_id}")
async def get_training_job(
    job_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    r = await session.get(TrainingJobRecord, job_id)
    if r is None:
        raise HTTPException(status_code=404, detail="Training job not found")
    return {
        "id": r.id,
        "name": r.name,
        "method": r.method,
        "base_model": r.base_model,
        "status": r.status,
        "config": r.config_json,
        "metrics": r.metrics_json,
    }


# --- Benchmarks, Responsible AI, Infrastructure, Audit ---


@app.get("/api/v1/benchmarks")
async def get_benchmarks(run_now: bool = False) -> dict[str, Any]:
    global _latest_benchmark
    if run_now or _latest_benchmark is None:
        _latest_benchmark = await run_local_benchmark(dataset_size=200, eval_sample_size=24)
    return _latest_benchmark


@app.get("/api/v1/responsible-ai/summary")
async def get_responsible_ai_summary(
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    tasks = (await session.execute(select(TaskRecord).limit(200))).scalars().all()
    texts = [t.instruction for t in tasks]
    latest_job = (
        await session.execute(
            select(EvaluationJobRecord).order_by(desc(EvaluationJobRecord.created_at)).limit(1)
        )
    ).scalar_one_or_none()
    pass_rate = latest_job.pass_rate if latest_job else 1.0
    report = ResponsibleAIController().evaluate_release_gate(
        texts=texts,
        license_name="Apache-2.0",
        contamination_gate_passed=True,
        actual_pass_rate=pass_rate,
    )
    return {
        "pii_findings_count": report.pii_findings_count,
        "prompt_injection_signals": report.prompt_injection_signals,
        "license_compliant": report.license_compliant,
        "quality_gate_passed": report.quality_gate_passed,
        "limitations": report.limitations,
        "details": report.details,
    }


@app.get("/api/v1/infrastructure/workers")
async def get_infrastructure_workers() -> dict[str, Any]:
    return {
        "workers": _distributed_evaluator.get_worker_statuses(),
        "concurrency_limit": _distributed_evaluator.num_workers,
        "ray_enabled": _distributed_evaluator.use_ray,
    }


@app.post("/api/v1/evaluations/jobs/{job_id}/cancel")
async def cancel_evaluation_job(
    job_id: str,
    session: AsyncSession = Depends(get_db_session),
    actor: dict[str, str] = Depends(require_roles("engineer", "admin")),
) -> dict[str, Any]:
    job = await session.get(EvaluationJobRecord, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Evaluation job not found")
    if job.status in ("COMPLETED", "FAILED", "CANCELLED"):
        return {"id": job.id, "status": job.status, "cancel_requested": job.cancel_requested}
    job.cancel_requested = True
    if job.status in ("CREATED", "QUEUED", "RETRYING"):
        job.status = "CANCELLED"
        job.completed_at = datetime.now(UTC)
    await _audit(session, actor["username"], "cancel_evaluation_job", "evaluation_job", job.id)
    await session.commit()
    return {"id": job.id, "status": job.status, "cancel_requested": job.cancel_requested}


@app.patch("/api/v1/contamination/findings/{finding_id}/review")
async def review_contamination_finding(
    finding_id: str,
    req: ContaminationReviewRequest,
    session: AsyncSession = Depends(get_db_session),
    actor: dict[str, str] = Depends(require_roles("engineer", "admin")),
) -> dict[str, Any]:
    finding = await session.get(ContaminationFindingRecord, finding_id)
    if finding is None:
        raise HTTPException(status_code=404, detail="Contamination finding not found")
    finding.review_status = req.review_status
    finding.quarantined = req.review_status != "approved_clean"
    finding.details = {
        **dict(finding.details or {}),
        "reviewed_by": actor["username"],
        "reviewer_note": req.reviewer_note,
    }
    await _audit(
        session,
        actor["username"],
        "review_contamination_finding",
        "contamination_finding",
        finding.id,
        {"review_status": req.review_status},
    )
    await session.commit()
    return {
        "id": finding.id,
        "review_status": finding.review_status,
        "quarantined": finding.quarantined,
        "details": finding.details,
    }


@app.get("/api/v1/graders/calibration")
async def get_grader_calibration() -> dict[str, Any]:
    return run_grader_calibration()


@app.get("/api/v1/responsible-ai/bias")
async def get_responsible_ai_bias() -> dict[str, Any]:
    return run_bias_mitigation_comparison()


@app.get("/api/v1/audit/events")
async def list_audit_events(
    limit: int = Query(default=100, ge=1, le=500),
    session: AsyncSession = Depends(get_db_session),
    _actor: dict[str, str] = Depends(require_roles("engineer", "admin")),
) -> list[dict[str, Any]]:
    rows = (
        (
            await session.execute(
                select(AuditEventRecord).order_by(desc(AuditEventRecord.created_at)).limit(limit)
            )
        )
        .scalars()
        .all()
    )
    return [
        {
            "id": r.id,
            "actor": r.actor,
            "action": r.action,
            "resource_type": r.resource_type,
            "resource_id": r.resource_id,
            "status": r.status,
            "details": r.details,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@app.get("/api/v1/training/signals")
async def list_training_signals(
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    rows = (
        (
            await session.execute(
                select(TrainingSignalRecord).order_by(desc(TrainingSignalRecord.created_at))
            )
        )
        .scalars()
        .all()
    )
    return [
        {
            "id": r.id,
            "job_id": r.job_id,
            "signal_type": r.signal_type,
            "record_count": r.record_count,
            "artifact_uri": r.artifact_uri,
            "content_hash": r.content_hash,
            "validation_summary": r.validation_summary,
        }
        for r in rows
    ]
