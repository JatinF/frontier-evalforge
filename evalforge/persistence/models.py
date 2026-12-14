"""SQLAlchemy 2.0 ORM models for Frontier EvalForge control and data planes."""

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _uuid() -> str:
    return str(uuid4())


class Base(DeclarativeBase):
    """Declarative base for all EvalForge ORM entities."""


class UserRecord(Base):
    """Platform users and RBAC roles."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    username: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="viewer")
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class ModelConfigRecord(Base):
    """Registered model adapter configurations."""

    __tablename__ = "model_configs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model_identifier: Mapped[str] = mapped_column(String(255), nullable=False)
    version: Mapped[str] = mapped_column(String(64), nullable=False, default="1.0.0")
    execution_mode: Mapped[str] = mapped_column(
        String(32), nullable=False, default="deterministic_dev"
    )
    capabilities: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    parameters: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class ExperimentRecord(Base):
    """Top-level evaluation or post-training experiments."""

    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    baseline_model_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("model_configs.id"), nullable=True
    )
    candidate_model_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("model_configs.id"), nullable=True
    )
    status: Mapped[str] = mapped_column(String(32), default="created", nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class TaxonomyCategoryRecord(Base):
    """Hierarchical capability taxonomy categories."""

    __tablename__ = "taxonomy_categories"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    taxonomy_version: Mapped[str] = mapped_column(String(32), nullable=False, default="1.0.0")
    domain: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    subcategory: Mapped[str] = mapped_column(String(64), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    target_task_count: Mapped[int] = mapped_column(Integer, default=20, nullable=False)
    __table_args__ = (
        UniqueConstraint("taxonomy_version", "domain", "subcategory", name="uq_taxonomy_cat"),
    )


class TaskRecord(Base):
    """Synthetic or curated evaluation tasks."""

    __tablename__ = "tasks"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    dataset_version: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    capability: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    subcategory: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    difficulty: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    environment_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    instruction: Mapped[str] = mapped_column(Text, nullable=False)
    input_schema: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    expected_output_schema: Mapped[dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )
    execution_constraints: Mapped[dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )
    reference_solution: Mapped[str] = mapped_column(Text, nullable=False)
    reference_solution_id: Mapped[str] = mapped_column(String(64), nullable=False)
    grader_config: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    reward_config: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    provenance: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    validation_status: Mapped[str] = mapped_column(
        String(32), default="pending", nullable=False, index=True
    )
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    split: Mapped[str] = mapped_column(String(32), default="unassigned", nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class DatasetRecord(Base):
    """Immutable versioned dataset registry."""

    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    task_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    manifest_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    artifact_uri: Mapped[str] = mapped_column(String(512), nullable=False)
    splits: Mapped[dict[str, int]] = mapped_column(JSON, default=dict, nullable=False)
    quality_gate_status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    provenance: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    license_name: Mapped[str] = mapped_column(String(64), default="Apache-2.0", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
    __table_args__ = (UniqueConstraint("name", "version", name="uq_dataset_name_version"),)


class DatasetMembershipRecord(Base):
    """Maps tasks to immutable dataset versions and splits."""

    __tablename__ = "dataset_memberships"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("datasets.id"), nullable=False, index=True
    )
    task_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("tasks.id"), nullable=False, index=True
    )
    split: Mapped[str] = mapped_column(String(32), nullable=False, default="train")
    __table_args__ = (UniqueConstraint("dataset_id", "task_id", name="uq_dataset_task"),)


class GraderConfigRecord(Base):
    """Versioned grader definitions."""

    __tablename__ = "grader_configs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    grader_type: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[str] = mapped_column(String(32), nullable=False, default="1.0.0")
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class EvaluationJobRecord(Base):
    """Durable distributed evaluation job state."""

    __tablename__ = "evaluation_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    experiment_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("experiments.id"), nullable=True
    )
    model_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("model_configs.id"), nullable=False, index=True
    )
    dataset_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("datasets.id"), nullable=False, index=True
    )
    split: Mapped[str] = mapped_column(String(32), default="eval", nullable=False)
    execution_mode: Mapped[str] = mapped_column(
        String(32), default="deterministic_dev", nullable=False
    )
    status: Mapped[str] = mapped_column(String(32), default="CREATED", nullable=False, index=True)
    worker_owner: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    attempt_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    dead_letter_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    total_tasks: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completed_tasks: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_tasks: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    pass_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    mean_reward: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    mean_latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    summary_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class EvaluationResultRecord(Base):
    """Per-task evaluation outcome and grader evidence."""

    __tablename__ = "evaluation_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    job_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("evaluation_jobs.id"), nullable=False, index=True
    )
    task_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("tasks.id"), nullable=False, index=True
    )
    model_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    passed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    reward: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    candidate_output: Mapped[str] = mapped_column(Text, default="", nullable=False)
    grader_evidence: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    reward_components: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    failure_category: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    worker_id: Mapped[str] = mapped_column(String(64), default="local-worker", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
    __table_args__ = (Index("ix_eval_results_job_task", "job_id", "task_id"),)


class AgentTrajectoryRecord(Base):
    """Observable multi-step agent actions and tool calls (no private chain-of-thought)."""

    __tablename__ = "agent_trajectories"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    job_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("evaluation_jobs.id"), nullable=False, index=True
    )
    task_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("tasks.id"), nullable=False, index=True
    )
    model_id: Mapped[str] = mapped_column(String(36), nullable=False)
    steps: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    total_steps: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_reward: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    terminated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    truncated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class ContaminationFindingRecord(Base):
    """Exact, near-duplicate, semantic, and benchmark overlap findings."""

    __tablename__ = "contamination_findings"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    dataset_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("datasets.id"), nullable=False, index=True
    )
    task_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    matched_task_id: Mapped[str] = mapped_column(String(64), nullable=False)
    detection_method: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    similarity_score: Mapped[float] = mapped_column(Float, nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, default="high")
    quarantined: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    review_status: Mapped[str] = mapped_column(String(32), default="quarantined", nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class CapabilityGapRecord(Base):
    """Identified capability weaknesses driving targeted synthetic data generation."""

    __tablename__ = "capability_gaps"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    job_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("evaluation_jobs.id"), nullable=False, index=True
    )
    model_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    capability: Mapped[str] = mapped_column(String(64), nullable=False)
    subcategory: Mapped[str] = mapped_column(String(64), nullable=False)
    difficulty: Mapped[str] = mapped_column(String(32), nullable=False)
    pass_rate: Mapped[float] = mapped_column(Float, nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    recommended_task_count: Mapped[int] = mapped_column(Integer, default=10, nullable=False)
    failure_modes: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class TrainingSignalRecord(Base):
    """Validated SFT, DPO, and GRPO training signal exports."""

    __tablename__ = "training_signals"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    job_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("evaluation_jobs.id"), nullable=False, index=True
    )
    signal_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    record_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    artifact_uri: Mapped[str] = mapped_column(String(512), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    validation_summary: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class TrainingJobRecord(Base):
    """Post-training experiment jobs (SFT, DPO, GRPO)."""

    __tablename__ = "training_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    method: Mapped[str] = mapped_column(String(32), nullable=False)
    base_model: Mapped[str] = mapped_column(String(255), nullable=False)
    dataset_signal_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("training_signals.id"), nullable=True
    )
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    checkpoint_uri: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AuditEventRecord(Base):
    """Immutable audit log of control-plane mutations and security events."""

    __tablename__ = "audit_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    actor: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="success", nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
