"""Reproducible Group Relative Policy Optimization (GRPO) entrypoint wired directly to RLVR rewards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from evalforge.graders.engine import AutomatedGraderEngine
from evalforge.rewards.engine import VerifiableRewardEngine
from evalforge.synthetic_data.schemas import SyntheticTask


def build_rlvr_reward_fn(
    task_lookup: dict[str, SyntheticTask],
) -> Any:
    """Return a TRL GRPO-compatible reward function backed by trusted graders & VerifiableRewardEngine.

    Preserves trusted task specifications, grader configurations, expected answers, and reward
    policies strictly on the trusted server side — never rewarding mere non-empty completions.
    """
    grader = AutomatedGraderEngine()
    reward_engine = VerifiableRewardEngine()

    def rlvr_reward_func(
        completions: list[str],
        task_id: list[str] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        ids = task_id or kwargs.get("task_ids") or []
        rewards: list[float] = []
        for idx, completion in enumerate(completions):
            tid = ids[idx] if idx < len(ids) else None
            task = task_lookup.get(tid) if tid is not None else None
            if task is None:
                # Fail closed: unknown task cannot receive positive reward
                rewards.append(0.0)
                continue
            grade = grader.grade(task, completion)
            breakdown = reward_engine.compute(grade, task.reward_config)
            rewards.append(breakdown.total_reward)
        return rewards

    return rlvr_reward_func


def verifiable_reward_fn(
    completions: list[str],
    tasks: list[SyntheticTask],
) -> list[float]:
    """Compute deterministic RLVR rewards for GRPO rollouts."""
    lookup = {t.task_id: t for t in tasks}
    fn = build_rlvr_reward_fn(lookup)
    return list(fn(completions=completions, task_id=[t.task_id for t in tasks]))


def run_grpo(
    dataset_path: Path,
    config_path: Path,
    output_dir: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute GRPO with verifiable RLVR rewards or dry-run validation."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    output_dir.mkdir(parents=True, exist_ok=True)

    task_lookup: dict[str, SyntheticTask] = {}
    for r in records:
        if "task_spec" in r and isinstance(r["task_spec"], dict):
            task = SyntheticTask.model_validate(r["task_spec"])
            task_lookup[task.task_id] = task

    if dry_run:
        summary = {
            "method": "grpo",
            "mode": "dry_run_validated",
            "base_model": cfg["model_name"],
            "record_count": len(records),
            "verifiable_task_specs_loaded": len(task_lookup),
            "num_generations": cfg["grpo"]["num_generations"],
            "beta": cfg["grpo"]["beta"],
            "reward_engine": "VerifiableRewardEngine",
            "output_dir": str(output_dir),
        }
        (output_dir / "grpo_manifest.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary

    try:
        from datasets import Dataset
        from peft import LoraConfig
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:
        raise RuntimeError(
            "Install optional ML extras (`pip install -e .[ml]`) to run live GRPO training."
        ) from exc

    if not task_lookup:
        raise ValueError(
            "GRPO training requires trusted `task_spec` metadata in JSONL records for RLVR grading."
        )

    ds = Dataset.from_list(
        [{"prompt": r["prompt"], "task_id": r["task_id"]} for r in records if r["task_id"] in task_lookup]
    )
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

    reward_fn = build_rlvr_reward_fn(task_lookup)
    trainer = GRPOTrainer(
        model=cfg["model_name"],
        reward_funcs=reward_fn,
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
