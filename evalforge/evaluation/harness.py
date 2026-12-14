"""End-to-end Evaluation Harness connecting adapters, environments, graders, and rewards."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from evalforge.graders.engine import AutomatedGraderEngine, GradeResult
from evalforge.model_adapters.adapters import ModelAdapter, ModelResponse
from evalforge.rewards.engine import RewardBreakdown, VerifiableRewardEngine
from evalforge.synthetic_data.schemas import SyntheticTask


@dataclass
class TaskEvaluationOutcome:
    """Complete result for evaluating one model on one verifiable task."""

    task: SyntheticTask
    response: ModelResponse
    grade: GradeResult
    reward: RewardBreakdown
    worker_id: str = "local-worker-0"


@dataclass
class EvaluationSummary:
    """Aggregated evaluation metrics with explicit execution_mode labeling."""

    model_id: str
    execution_mode: str
    total_tasks: int
    passed_tasks: int
    pass_rate: float
    mean_reward: float
    mean_latency_ms: float
    total_cost_usd: float
    by_capability: dict[str, dict[str, Any]] = field(default_factory=dict)
    by_difficulty: dict[str, dict[str, Any]] = field(default_factory=dict)
    failure_categories: dict[str, int] = field(default_factory=dict)


class EvaluationHarness:
    """Executes verifiable evaluations and aggregates statistical summaries."""

    def __init__(
        self,
        grader: AutomatedGraderEngine | None = None,
        reward_engine: VerifiableRewardEngine | None = None,
    ) -> None:
        self.grader = grader or AutomatedGraderEngine()
        self.reward_engine = reward_engine or VerifiableRewardEngine()

    def evaluate_task(
        self,
        task: SyntheticTask,
        adapter: ModelAdapter,
        worker_id: str = "local-worker-0",
    ) -> TaskEvaluationOutcome:
        """Evaluate a single task cleanly with separated execution and reward calculation."""
        response = adapter.generate(task.instruction, task=task)
        grade = self.grader.grade(task, response.text, latency_ms=response.latency_ms)
        reward = self.reward_engine.compute(grade, task.reward_config)
        return TaskEvaluationOutcome(
            task=task,
            response=response,
            grade=grade,
            reward=reward,
            worker_id=worker_id,
        )

    def summarize(
        self,
        outcomes: list[TaskEvaluationOutcome],
        model_id: str,
        execution_mode: str,
    ) -> EvaluationSummary:
        """Compute real aggregated statistics from task outcomes."""
        total = len(outcomes)
        if total == 0:
            return EvaluationSummary(
                model_id=model_id,
                execution_mode=execution_mode,
                total_tasks=0,
                passed_tasks=0,
                pass_rate=0.0,
                mean_reward=0.0,
                mean_latency_ms=0.0,
                total_cost_usd=0.0,
            )

        passed = sum(1 for o in outcomes if o.grade.passed)
        mean_reward = sum(o.reward.total_reward for o in outcomes) / total
        mean_latency = sum(o.response.latency_ms for o in outcomes) / total
        total_cost = sum(o.response.cost_usd for o in outcomes)

        by_cap: dict[str, list[TaskEvaluationOutcome]] = {}
        by_diff: dict[str, list[TaskEvaluationOutcome]] = {}
        failures: dict[str, int] = {}

        for o in outcomes:
            by_cap.setdefault(o.task.capability, []).append(o)
            by_diff.setdefault(o.task.difficulty.value, []).append(o)
            if o.grade.failure_category:
                failures[o.grade.failure_category] = failures.get(o.grade.failure_category, 0) + 1

        cap_summary = {
            k: {
                "total": len(v),
                "passed": sum(1 for x in v if x.grade.passed),
                "pass_rate": round(sum(1 for x in v if x.grade.passed) / len(v), 4),
                "mean_reward": round(sum(x.reward.total_reward for x in v) / len(v), 4),
            }
            for k, v in by_cap.items()
        }
        diff_summary = {
            k: {
                "total": len(v),
                "passed": sum(1 for x in v if x.grade.passed),
                "pass_rate": round(sum(1 for x in v if x.grade.passed) / len(v), 4),
                "mean_reward": round(sum(x.reward.total_reward for x in v) / len(v), 4),
            }
            for k, v in by_diff.items()
        }

        return EvaluationSummary(
            model_id=model_id,
            execution_mode=execution_mode,
            total_tasks=total,
            passed_tasks=passed,
            pass_rate=round(passed / total, 4),
            mean_reward=round(mean_reward, 4),
            mean_latency_ms=round(mean_latency, 3),
            total_cost_usd=round(total_cost, 6),
            by_capability=cap_summary,
            by_difficulty=diff_summary,
            failure_categories=failures,
        )
