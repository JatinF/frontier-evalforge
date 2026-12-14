"""Capability gap analysis and baseline-vs-candidate model comparison engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from evalforge.evaluation.harness import TaskEvaluationOutcome


@dataclass
class CapabilityGap:
    """Actionable capability weakness derived from real evaluation outcomes."""

    capability: str
    subcategory: str
    difficulty: str
    pass_rate: float
    sample_count: int
    severity: str
    recommended_task_count: int
    failure_modes: list[str] = field(default_factory=list)


class CapabilityAnalyzer:
    """Identifies capability gaps and computes baseline vs candidate regression reports."""

    def analyze_gaps(
        self,
        outcomes: list[TaskEvaluationOutcome],
        pass_rate_threshold: float = 0.80,
    ) -> list[CapabilityGap]:
        """Group outcomes by (capability, subcategory, difficulty) and rank weaknesses."""
        buckets: dict[tuple[str, str, str], list[TaskEvaluationOutcome]] = {}
        for o in outcomes:
            key = (o.task.capability, o.task.subcategory, o.task.difficulty.value)
            buckets.setdefault(key, []).append(o)

        gaps: list[CapabilityGap] = []
        for (cap, subcat, diff), group in buckets.items():
            passed = sum(1 for item in group if item.grade.passed)
            rate = passed / max(len(group), 1)
            if rate < pass_rate_threshold:
                failures = sorted(
                    {
                        item.grade.failure_category
                        for item in group
                        if item.grade.failure_category is not None
                    }
                )
                severity = "critical" if rate < 0.40 else ("high" if rate < 0.65 else "medium")
                recommended = 15 if severity == "critical" else (10 if severity == "high" else 5)
                gaps.append(
                    CapabilityGap(
                        capability=cap,
                        subcategory=subcat,
                        difficulty=diff,
                        pass_rate=round(rate, 4),
                        sample_count=len(group),
                        severity=severity,
                        recommended_task_count=recommended,
                        failure_modes=failures,
                    )
                )

        gaps.sort(key=lambda g: (g.pass_rate, -g.sample_count))
        return gaps

    def compare_models(
        self,
        baseline_summary: dict[str, Any],
        candidate_summary: dict[str, Any],
        regression_tolerance: float = 0.02,
    ) -> dict[str, Any]:
        """Compare baseline and candidate evaluation summaries with regression flags."""
        base_pass = float(baseline_summary.get("pass_rate", 0.0))
        cand_pass = float(candidate_summary.get("pass_rate", 0.0))
        pass_delta = round(cand_pass - base_pass, 4)

        base_reward = float(baseline_summary.get("mean_reward", 0.0))
        cand_reward = float(candidate_summary.get("mean_reward", 0.0))
        reward_delta = round(cand_reward - base_reward, 4)

        base_caps = baseline_summary.get("by_capability", {})
        cand_caps = candidate_summary.get("by_capability", {})
        all_caps = sorted(set(base_caps.keys()) | set(cand_caps.keys()))

        capability_deltas: dict[str, dict[str, Any]] = {}
        regressions: list[str] = []
        for cap in all_caps:
            b_rate = float(base_caps.get(cap, {}).get("pass_rate", 0.0))
            c_rate = float(cand_caps.get(cap, {}).get("pass_rate", 0.0))
            delta = round(c_rate - b_rate, 4)
            regressed = delta < -regression_tolerance
            if regressed:
                regressions.append(cap)
            capability_deltas[cap] = {
                "baseline_pass_rate": b_rate,
                "candidate_pass_rate": c_rate,
                "delta": delta,
                "regressed": regressed,
            }

        release_gate_passed = (pass_delta >= -regression_tolerance) and (len(regressions) == 0)
        return {
            "baseline_model": baseline_summary.get("model_id"),
            "candidate_model": candidate_summary.get("model_id"),
            "baseline_execution_mode": baseline_summary.get("execution_mode"),
            "candidate_execution_mode": candidate_summary.get("execution_mode"),
            "overall_pass_rate_delta": pass_delta,
            "mean_reward_delta": reward_delta,
            "capability_deltas": capability_deltas,
            "regressions": regressions,
            "release_gate_passed": release_gate_passed,
        }
