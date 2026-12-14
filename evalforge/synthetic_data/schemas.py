"""Core task, grader, reward, and dataset Pydantic schemas."""

import hashlib
import json
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, computed_field


class DifficultyLevel(StrEnum):
    """Four-tier task difficulty taxonomy."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    FRONTIER = "frontier"


class EnvironmentType(StrEnum):
    """Supported verifiable RL and evaluation environments."""

    PYTHON = "python"
    JAVA = "java"
    SQL = "sql"
    MATH = "math"
    TOOL_USE = "tool_use"
    AGENTIC = "agentic"


class ValidationStatus(StrEnum):
    """Lifecycle validation status for synthetic tasks."""

    PENDING = "pending"
    VALIDATED = "validated"
    REJECTED = "rejected"
    QUARANTINED = "quarantined"


class ExecutionConstraints(BaseModel):
    """Resource and runtime constraints enforced during task evaluation."""

    timeout_seconds: float = Field(default=5.0, ge=0.5, le=120.0)
    max_memory_mb: int = Field(default=256, ge=32, le=4096)
    max_output_bytes: int = Field(default=65536, ge=1024, le=1048576)
    network_allowed: bool = False
    max_steps: int = Field(default=8, ge=1, le=50)


class GraderConfig(BaseModel):
    """Configuration for deterministic or hybrid grading."""

    grader_type: str
    version: str = "1.0.0"
    test_cases: list[dict[str, Any]] = Field(default_factory=list)
    expected_answer: Any = None
    tolerance: float = 1e-6
    required_tools: list[str] = Field(default_factory=list)
    rubric_criteria: list[str] = Field(default_factory=list)
    sql_fixture: dict[str, Any] = Field(default_factory=dict)


class RewardConfig(BaseModel):
    """Reward computation weights and clipping configuration."""

    version: str = "1.0.0"
    mode: str = "composite"
    correctness_weight: float = Field(default=0.80, ge=0.5, le=1.0)
    constraint_weight: float = Field(default=0.10, ge=0.0, le=0.5)
    efficiency_weight: float = Field(default=0.10, ge=0.0, le=0.5)
    min_reward: float = 0.0
    max_reward: float = 1.0
    require_mandatory_correctness: bool = True


class ProvenanceMetadata(BaseModel):
    """Task generation lineage and licensing metadata."""

    generator_mode: str = "deterministic_template"
    generator_version: str = "1.0.0"
    source_model: str = "template-engine-v1"
    seed: int = 42
    template_id: str = ""
    mutation_applied: str | None = None
    license_name: str = "Apache-2.0"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SyntheticTask(BaseModel):
    """Canonical task specification across generation, evaluation, and training."""

    task_id: str
    dataset_version: str = "v1.0.0"
    capability: str
    subcategory: str
    difficulty: DifficultyLevel
    environment_type: EnvironmentType
    instruction: str
    input_schema: dict[str, Any] = Field(default_factory=dict)
    expected_output_schema: dict[str, Any] = Field(default_factory=dict)
    execution_constraints: ExecutionConstraints = Field(default_factory=ExecutionConstraints)
    reference_solution: str
    reference_solution_id: str
    grader_config: GraderConfig
    reward_config: RewardConfig = Field(default_factory=RewardConfig)
    provenance: ProvenanceMetadata = Field(default_factory=ProvenanceMetadata)
    validation_status: ValidationStatus = ValidationStatus.PENDING
    split: str = "unassigned"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def content_hash(self) -> str:
        """Deterministic SHA-256 hash of normalized task instruction and test payload."""
        canonical = json.dumps(
            {
                "capability": self.capability,
                "subcategory": self.subcategory,
                "environment_type": self.environment_type.value,
                "instruction": " ".join(self.instruction.strip().lower().split()),
                "expected_answer": self.grader_config.expected_answer,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()
