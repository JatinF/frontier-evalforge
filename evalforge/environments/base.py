"""Common Gymnasium-compatible verifiable RL environment contract."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
from gymnasium import spaces

from evalforge.synthetic_data.schemas import SyntheticTask


@dataclass
class EpisodeStepRecord:
    """Single observable step in an RL episode (never stores private chain-of-thought)."""

    step_index: int
    action: str
    observation: dict[str, Any]
    reward: float
    terminated: bool
    truncated: bool
    duration_ms: float
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeReplay:
    """Complete reproducible episode trace."""

    task_id: str
    environment_type: str
    seed: int | None
    steps: list[EpisodeStepRecord]
    total_reward: float
    terminated: bool
    truncated: bool
    total_duration_ms: float


class VerifiableTaskEnv(gym.Env[dict[str, Any], str], ABC):
    """Base Gymnasium environment for verifiable LLM evaluation and RLVR."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, task: SyntheticTask) -> None:
        super().__init__()
        self.task = task
        self.max_steps = task.execution_constraints.max_steps
        self.action_space = spaces.Text(max_length=32768)
        self.observation_space = spaces.Dict(
            {
                "step": spaces.Discrete(self.max_steps + 2),
                "done": spaces.Discrete(2),
            }
        )
        self._step_count = 0
        self._done = False
        self._seed: int | None = None
        self._history: list[EpisodeStepRecord] = []
        self._state: dict[str, Any] = {}

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        super().reset(seed=seed)
        self._seed = seed
        self._step_count = 0
        self._done = False
        self._history = []
        self._state = {"instruction": self.task.instruction, "feedback": ""}
        obs = self._build_observation()
        info = {
            "task_id": self.task.task_id,
            "environment_type": self.task.environment_type.value,
            "max_steps": self.max_steps,
        }
        return obs, info

    def step(
        self, action: str
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if self._done:
            raise RuntimeError("Episode already terminated; call reset() before step().")
        start = time.perf_counter()
        self._step_count += 1
        reward, terminated, info = self._evaluate_action(action)
        truncated = (not terminated) and (self._step_count >= self.max_steps)
        self._done = terminated or truncated
        obs = self._build_observation()
        duration_ms = (time.perf_counter() - start) * 1000.0
        self._history.append(
            EpisodeStepRecord(
                step_index=self._step_count,
                action=action,
                observation=obs,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                duration_ms=duration_ms,
                info=info,
            )
        )
        return obs, reward, terminated, truncated, info

    def _build_observation(self) -> dict[str, Any]:
        return {
            "step": self._step_count,
            "done": int(self._done),
            "instruction": self.task.instruction,
            "feedback": self._state.get("feedback", ""),
        }

    def get_replay(self) -> EpisodeReplay:
        """Return immutable episode trace for trajectory storage and replay."""
        total_reward = sum(s.reward for s in self._history)
        total_duration = sum(s.duration_ms for s in self._history)
        terminated = bool(self._history and self._history[-1].terminated)
        truncated = bool(self._history and self._history[-1].truncated)
        return EpisodeReplay(
            task_id=self.task.task_id,
            environment_type=self.task.environment_type.value,
            seed=self._seed,
            steps=list(self._history),
            total_reward=total_reward,
            terminated=terminated,
            truncated=truncated,
            total_duration_ms=total_duration,
        )

    @abstractmethod
    def _evaluate_action(self, action: str) -> tuple[float, bool, dict[str, Any]]:
        """Domain-specific action execution and verification."""
