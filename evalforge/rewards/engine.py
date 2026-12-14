"""Deterministic, correctness-dominated RLVR Reward Engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from evalforge.graders.engine import GradeResult
from evalforge.synthetic_data.schemas import RewardConfig


@dataclass(frozen=True)
class RewardBreakdown:
    """Auditable breakdown of a verifiable reward calculation."""

    total_reward: float
    correctness_component: float
    constraint_component: float
    efficiency_component: float
    gated_by_correctness: bool
    reward_version: str
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_reward": self.total_reward,
            "correctness_component": self.correctness_component,
            "constraint_component": self.constraint_component,
            "efficiency_component": self.efficiency_component,
            "gated_by_correctness": self.gated_by_correctness,
            "reward_version": self.reward_version,
            "mode": self.mode,
        }


class VerifiableRewardEngine:
    """Computes bounded, deterministic rewards where correctness dominates."""

    def compute(self, grade: GradeResult, config: RewardConfig) -> RewardBreakdown:
        """Calculate reward from trusted GradeResult.

        Invariant: A candidate that fails mandatory correctness or violates constraints
        can never receive a passing reward (>= 0.5) purely from speed or formatting.
        """
        if grade.constraint_score < 1.0:
            return RewardBreakdown(
                total_reward=config.min_reward,
                correctness_component=0.0,
                constraint_component=0.0,
                efficiency_component=0.0,
                gated_by_correctness=True,
                reward_version=config.version,
                mode=config.mode,
            )

        if config.mode == "binary":
            val = config.max_reward if grade.passed else config.min_reward
            return RewardBreakdown(
                total_reward=round(val, 6),
                correctness_component=round(val, 6),
                constraint_component=0.0,
                efficiency_component=0.0,
                gated_by_correctness=not grade.passed,
                reward_version=config.version,
                mode=config.mode,
            )

        weight_sum = config.correctness_weight + config.constraint_weight + config.efficiency_weight
        cw = config.correctness_weight / weight_sum
        kw = config.constraint_weight / weight_sum
        ew = config.efficiency_weight / weight_sum

        if config.require_mandatory_correctness and not grade.passed:
            # Partial credit capped strictly below 0.45 and scaled by correctness only
            partial = min(0.45, grade.correctness_score * 0.45)
            clamped = max(config.min_reward, min(config.max_reward, partial))
            return RewardBreakdown(
                total_reward=round(clamped, 6),
                correctness_component=round(clamped, 6),
                constraint_component=0.0,
                efficiency_component=0.0,
                gated_by_correctness=True,
                reward_version=config.version,
                mode=config.mode,
            )

        c_comp = cw * grade.correctness_score
        k_comp = kw * grade.constraint_score
        e_comp = ew * grade.efficiency_score
        raw = c_comp + k_comp + e_comp
        clamped = max(config.min_reward, min(config.max_reward, raw))
        return RewardBreakdown(
            total_reward=round(clamped, 6),
            correctness_component=round(c_comp, 6),
            constraint_component=round(k_comp, 6),
            efficiency_component=round(e_comp, 6),
            gated_by_correctness=False,
            reward_version=config.version,
            mode=config.mode,
        )
