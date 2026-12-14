"""Reproducible Supervised Fine-Tuning (SFT) entrypoint using TRL + PEFT LoRA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


def load_sft_dataset(jsonl_path: Path) -> list[dict[str, Any]]:
    """Load and validate SFT JSONL training signals."""
    records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for r in records:
        if not r.get("prompt") or not r.get("completion"):
            raise ValueError(f"Invalid SFT record missing prompt/completion: {r.get('task_id')}")
    return records


def run_sft(
    dataset_path: Path,
    config_path: Path,
    output_dir: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute SFT training (or validate config & dataset in dry-run mode on CPU-only hosts)."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    records = load_sft_dataset(dataset_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        summary = {
            "method": "sft",
            "mode": "dry_run_validated",
            "base_model": cfg["model_name"],
            "record_count": len(records),
            "lora_rank": cfg["lora"]["r"],
            "output_dir": str(output_dir),
        }
        (output_dir / "sft_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    try:
        from peft import LoraConfig  # type: ignore[import-not-found]
        from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]

        from datasets import Dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Install optional ML extras (`pip install -e .[ml]`) to run live SFT training."
        ) from exc

    ds = Dataset.from_list(
        [{"text": f"### Instruction:\n{r['prompt']}\n\n### Solution:\n{r['completion']}"} for r in records]
    )
    peft_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        target_modules=cfg["lora"]["target_modules"],
        task_type="CAUSAL_LM",
    )
    sft_cfg = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=cfg["training"]["num_train_epochs"],
        per_device_train_batch_size=cfg["training"]["per_device_train_batch_size"],
        learning_rate=cfg["training"]["learning_rate"],
        seed=cfg["seed"],
        logging_steps=5,
        save_strategy="epoch",
    )
    trainer = SFTTrainer(
        model=cfg["model_name"],
        args=sft_cfg,
        train_dataset=ds,
        peft_config=peft_cfg,
    )
    train_out = trainer.train()
    trainer.save_model(str(output_dir / "checkpoint"))
    return {
        "method": "sft",
        "mode": "executed",
        "global_step": train_out.global_step,
        "training_loss": float(train_out.training_loss),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Frontier EvalForge SFT Trainer")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("training/configs/lora_default.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path(".evalforge/checkpoints/sft"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_sft(args.dataset, args.config, args.output_dir, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
