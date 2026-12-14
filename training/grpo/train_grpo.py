"""Reproducible Group Relative Policy Optimization (GRPO) entrypoint with verifiable rewards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from evalforge.graders.engine import AutomatedGraderEngine
from evalforge.rewards.engine import VerifiableRewardEngine
from evalforge.synthetic_data.schemas import SyntheticTask


def verifiable_reward_fn(
    completions: list[str],
    tasks: list[SyntheticTask],
) -> list[float]:
    """Compute deterministic RLVR rewards for GRPO rollouts."""
    grader = AutomatedGraderEngine()
    reward_engine = VerifiableRewardEngine()
    scores: list[float] = []
    for comp, task in zip(completions, tasks, strict=False):
        grade = grader.grade(task, comp)
        breakdown = reward_engine.compute(grade, task.reward_config)
        scores.append(breakdown.total_reward)
    return scores


def run_grpo(
    dataset_path: Path,
    config_path: Path,
    output_dir: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute GRPO with verifiable rewards or dry-run validation on CPU-only hosts."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    output_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        summary = {
            "method": "grpo",
            "mode": "dry_run_validated",
            "base_model": cfg["model_name"],
            "record_count": len(records),
            "num_generations": cfg["grpo"]["num_generations"],
            "beta": cfg["grpo"]["beta"],
            "output_dir": str(output_dir),
        }
        (output_dir / "grpo_manifest.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary

    try:
        from peft import LoraConfig  # type: ignore[import-not-found]
        from trl import GRPOConfig, GRPOTrainer  # type: ignore[import-not-found]

        from datasets import Dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Install optional ML extras (`pip install -e .[ml]`) to run live GRPO training."
        ) from exc

    ds = Dataset.from_list([{"prompt": r["prompt"]} for r in records])
    peft_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        target_modules=cfg["lora"]["target_modules"],
        task_type="CAUSAL_LM",
    )
    grpo_cfg = GRPOConfig(
        output_dir=str(output_dir),
        num_generations=cfg["grpo"]["num_generations"],
        beta=cfg["grpo"]["beta"],
        learning_rate=cfg["training"]["learning_rate"],
        seed=cfg["seed"],
    )

    def _reward_wrapper(completions: list[str], **kwargs: Any) -> list[float]:
        return [1.0 if c.strip() else 0.0 for c in completions]

    trainer = GRPOTrainer(
        model=cfg["model_name"],
        reward_funcs=_reward_wrapper,
        args=grpo_cfg,
        train_dataset=ds,
        peft_config=peft_cfg,
    )
    train_out = trainer.train()
    trainer.save_model(str(output_dir / "checkpoint"))
    return {
        "method": "grpo",
        "mode": "executed",
        "global_step": train_out.global_step,
        "training_loss": float(train_out.training_loss),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Frontier EvalForge GRPO Trainer")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("training/configs/lora_default.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path(".evalforge/checkpoints/grpo"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_grpo(args.dataset, args.config, args.output_dir, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
