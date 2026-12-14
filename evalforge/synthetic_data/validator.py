"""Reference solution validator ensuring every promoted synthetic task is solvable."""

from __future__ import annotations

from dataclasses import dataclass

from evalforge.graders.engine import AutomatedGraderEngine
from evalforge.synthetic_data.schemas import SyntheticTask, ValidationStatus


@dataclass
class ValidationReport:
    """Summary of reference solution verification across a task batch."""

    total: int
    validated: int
    rejected: int
    rejected_task_ids: list[str]


class ReferenceSolutionValidator:
    """Executes each task's reference solution in its verifiable environment before promotion."""

    def __init__(self, grader: AutomatedGraderEngine | None = None) -> None:
        self.grader = grader or AutomatedGraderEngine()

    def validate_batch(
        self, tasks: list[SyntheticTask]
    ) -> tuple[list[SyntheticTask], ValidationReport]:
        """Validate every task and mark VALIDATED or REJECTED."""
        updated: list[SyntheticTask] = []
        rejected_ids: list[str] = []
        validated_count = 0

        for task in tasks:
            if not task.instruction.strip() or not task.reference_solution.strip():
                updated.append(task.model_copy(update={"validation_status": ValidationStatus.REJECTED}))
                rejected_ids.append(task.task_id)
                continue

            grade = self.grader.grade(task, task.reference_solution)
            if grade.passed:
                validated_count += 1
                updated.append(
                    task.model_copy(update={"validation_status": ValidationStatus.VALIDATED})
                )
            else:
                rejected_ids.append(task.task_id)
                updated.append(
                    task.model_copy(update={"validation_status": ValidationStatus.REJECTED})
                )

        return updated, ValidationReport(
            total=len(tasks),
            validated=validated_count,
            rejected=len(rejected_ids),
            rejected_task_ids=rejected_ids,
        )
