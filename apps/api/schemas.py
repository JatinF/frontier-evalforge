"""Pydantic request and response schemas for the FastAPI Control Plane."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class UserRegisterRequest(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=8, max_length=128)


class TokenRequest(BaseModel):
    """Password-authenticated login request (role is always derived server-side)."""

    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=8, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str


class ModelRegisterRequest(BaseModel):
    name: str = Field(min_length=2, max_length=128)
    provider: str = Field(pattern="^(deterministic_dev|openai|anthropic|huggingface_local|llama_local)$")
    model_identifier: str = Field(min_length=1, max_length=255)
    version: str = "1.0.0"
    parameters: dict[str, Any] = Field(default_factory=dict)


class DatasetGenerateRequest(BaseModel):
    name: str = Field(default="evalforge-synthetic", min_length=2, max_length=128)
    version: str = Field(default="v1.0.0", min_length=1, max_length=64)
    count: int = Field(default=60, ge=5, le=2000)
    seed: int = Field(default=42)
    domains: list[str] | None = None
    seed_contamination_examples: bool = False
    license_name: str = "Apache-2.0"


class EvaluationJobRequest(BaseModel):
    model_id: str
    dataset_id: str
    split: str = Field(default="all", pattern="^(all|train|val|eval)$")
    idempotency_key: str | None = None
    num_workers: int = Field(default=4, ge=1, le=16)
    async_mode: bool = False


class ContaminationReviewRequest(BaseModel):
    review_status: str = Field(pattern="^(quarantined|confirmed_contaminated|approved_clean)$")
    reviewer_note: str = Field(default="", max_length=500)


class TrainingJobRequest(BaseModel):
    name: str = Field(min_length=2, max_length=128)
    method: str = Field(pattern="^(sft|dpo|grpo)$")
    base_model: str = Field(default="Qwen/Qwen2.5-0.5B-Instruct")
    dataset_signal_id: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
