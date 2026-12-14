"""Training signal generation pipeline (SFT, DPO preferences, GRPO rewards, trajectories)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from evalforge.evaluation.harness import TaskEvaluationOutcome
from evalforge.persistence.object_store import ObjectStore


@dataclass
class ExportedSignalBundle:
    """Metadata and integrity hashes for exported training datasets."""

    sft_uri: str
    sft_hash: str
    sft_count: int
    dpo_uri: str
    dpo_hash: str
    dpo_count: int
    grpo_uri: str
    grpo_hash: str
    grpo_count: int
    parquet_uri: str
    validation_summary: dict[str, Any]


class TrainingSignalPipeline:
    """Converts validated evaluation outcomes into SFT, DPO, and GRPO datasets."""

    def __init__(self, object_store: ObjectStore | None = None) -> None:
        self.object_store = object_store or ObjectStore()

    def build_and_export(
        self,
        job_id: str,
        outcomes: list[TaskEvaluationOutcome],
        *,
        require_train_split: bool = True,
    ) -> ExportedSignalBundle:
        """Generate, validate, and export SFT, DPO, and GRPO training signals.

        Enforces strict training data integrity:
        - ONLY tasks with `validation_status == ValidationStatus.VALIDATED` are permitted.
        - Rejects `pending`, `rejected`, and `quarantined` tasks unconditionally.
        - When `require_train_split=True` (default), permits ONLY `split == "train"` and
          rejects `unassigned`, `val`, `eval`, and `quarantined` partitions to guarantee
          zero held-out leakage.
        """
        from evalforge.synthetic_data.schemas import ValidationStatus

        now = datetime.now(UTC).isoformat()
        sft_records: list[dict[str, Any]] = []
        dpo_records: list[dict[str, Any]] = []
        grpo_records: list[dict[str, Any]] = []
        seen_sft_keys: set[str] = set()
        skipped_invalid = 0
        excluded_by_status: dict[str, int] = {}
        excluded_by_split: dict[str, int] = {}

        for o in outcomes:
            if o.task.validation_status != ValidationStatus.VALIDATED:
                st = o.task.validation_status.value
                excluded_by_status[st] = excluded_by_status.get(st, 0) + 1
                continue
            if require_train_split and o.task.split != "train":
                sp = o.task.split
                excluded_by_split[sp] = excluded_by_split.get(sp, 0) + 1
                continue
            if not o.task.instruction.strip() or not o.task.reference_solution.strip():
                skipped_invalid += 1
                continue
            if not (0.0 <= o.reward.total_reward <= 1.0):
                skipped_invalid += 1
                continue

            base_meta = {
                "task_id": o.task.task_id,
                "dataset_version": o.task.dataset_version,
                "capability": o.task.capability,
                "subcategory": o.task.subcategory,
                "difficulty": o.task.difficulty.value,
                "model_id": o.response.model_id,
                "execution_mode": o.response.execution_mode,
                "grader_type": o.grade.grader_type,
                "grader_version": o.grade.grader_version,
                "reward_version": o.reward.reward_version,
                "license": o.task.provenance.license_name,
                "generated_at": now,
            }

            # 1. SFT example (either verified passing output or verified reference correction)
            sft_completion = o.response.text if o.grade.passed else o.task.reference_solution
            sft_key = f"{o.task.task_id}:{hash(sft_completion)}"
            if sft_key not in seen_sft_keys:
                seen_sft_keys.add(sft_key)
                sft_records.append(
                    {
                        **base_meta,
                        "prompt": o.task.instruction,
                        "completion": sft_completion,
                        "source": "verified_model_output" if o.grade.passed else "reference_correction",
                        "reward": 1.0 if not o.grade.passed else o.reward.total_reward,
                    }
                )

            # 2. DPO chosen/rejected pair (when candidate failed and differs from verified reference)
            if not o.grade.passed and o.response.text.strip() != o.task.reference_solution.strip():
                dpo_records.append(
                    {
                        **base_meta,
                        "prompt": o.task.instruction,
                        "chosen": o.task.reference_solution,
                        "rejected": o.response.text,
                        "chosen_reward": 1.0,
                        "rejected_reward": o.reward.total_reward,
                        "failure_category": o.grade.failure_category or "incorrect_output",
                    }
                )

            # 3. GRPO / RLVR reward record (preserves trusted task_spec for live RLVR grading)
            grpo_records.append(
                {
                    **base_meta,
                    "prompt": o.task.instruction,
                    "response": o.response.text,
                    "passed": o.grade.passed,
                    "reward": o.reward.total_reward,
                    "reward_components": o.reward.to_dict(),
                    "trajectory_steps": o.grade.trajectory_steps,
                    "task_spec": o.task.model_dump(mode="json"),
                }
            )

        ns = f"training_signals/{job_id}"
        sft_art = self.object_store.put_jsonl(ns, "sft.jsonl", sft_records)
        dpo_art = self.object_store.put_jsonl(ns, "dpo.jsonl", dpo_records)
        grpo_art = self.object_store.put_jsonl(ns, "grpo.jsonl", grpo_records)

        parquet_path = self.object_store.root_dir / ns / "grpo_rewards.parquet"
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [
                {
                    "task_id": r["task_id"],
                    "capability": r["capability"],
                    "difficulty": r["difficulty"],
                    "model_id": r["model_id"],
                    "passed": r["passed"],
                    "reward": r["reward"],
                }
                for r in grpo_records
            ]
        ).to_parquet(parquet_path, index=False)

        excluded_total = sum(excluded_by_status.values()) + sum(excluded_by_split.values())
        validation_summary = {
            "total_outcomes": len(outcomes),
            "sft_count": len(sft_records),
            "dpo_count": len(dpo_records),
            "grpo_count": len(grpo_records),
            "skipped_invalid": skipped_invalid,
            "excluded_heldout_or_unvalidated": excluded_total,
            "excluded_by_status": excluded_by_status,
            "excluded_by_split": excluded_by_split,
            "strict_train_only_enforced": require_train_split,
            "all_rewards_bounded": all(0.0 <= r["reward"] <= 1.0 for r in grpo_records),
            "all_preferences_distinct": all(
                r["chosen"].strip() != r["rejected"].strip() for r in dpo_records
            ),
        }

        return ExportedSignalBundle(
            sft_uri=sft_art.uri,
            sft_hash=sft_art.content_hash,
            sft_count=len(sft_records),
            dpo_uri=dpo_art.uri,
            dpo_hash=dpo_art.content_hash,
            dpo_count=len(dpo_records),
            grpo_uri=grpo_art.uri,
            grpo_hash=grpo_art.content_hash,
            grpo_count=len(grpo_records),
            parquet_uri=f"local://{ns}/grpo_rewards.parquet",
            validation_summary=validation_summary,
        )
