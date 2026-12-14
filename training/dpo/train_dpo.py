"""Reproducible Direct Preference Optimization (DPO) entrypoint using TRL + PEFT LoRA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


def load_dpo_dataset(jsonl_path: Path) -> list[dict[str, Any]]:
    """Load and validate DPO chosen/rejected preference pairs."""
    records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for r in records:
        if not r.get("prompt") or not r.get("chosen") or not r.get("rejected"):
            raise ValueError(f"Invalid DPO pair missing required fields: {r.get('task_id')}")
        if r["chosen"].strip() == r["rejected"].strip():
            raise ValueError(f"Invalid DPO pair with identical chosen/rejected: {r.get('task_id')}")
    return records


def run_dpo(
    dataset_path: Path,
    config_path: Path,
    output_dir: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute DPO training or dry-run validation."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    records = load_dpo_dataset(dataset_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        summary = {
            "method": "dpo",
            "mode": "dry_run_validated",
            "base_model": cfg["model_name"],
            "pair_count": len(records),
            "beta": cfg["dpo"]["beta"],
            "output_dir": str(output_dir),
        }
        (output_dir / "dpo_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    try:
        from peft import LoraConfig  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoTokenizer,
        )
        from trl import DPOConfig, DPOTrainer  # type: ignore[import-not-found]

        from datasets import Dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Install optional ML extras (`pip install -e .[ml]`) to run live DPO training."
        ) from exc

    ds = Dataset.from_list(
        [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in records]
    )
    model = AutoModelForCausalLM.from_pretrained(cfg["model_name"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    peft_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        target_modules=cfg["lora"]["target_modules"],
        task_type="CAUSAL_LM",
    )
    dpo_cfg = DPOConfig(
        output_dir=str(output_dir),
        beta=cfg["dpo"]["beta"],
        num_train_epochs=cfg["training"]["num_train_epochs"],
        per_device_train_batch_size=cfg["training"]["per_device_train_batch_size"],
        learning_rate=cfg["training"]["learning_rate"],
        seed=cfg["seed"],
    )
    trainer = DPOTrainer(
        model=model,
        args=dpo_cfg,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=peft_cfg,
    )
    train_out = trainer.train()
    trainer.save_model(str(output_dir / "checkpoint"))
    return {
        "method": "dpo",
        "mode": "executed",
        "global_step": train_out.global_step,
        "training_loss": float(train_out.training_loss),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Frontier EvalForge DPO Trainer")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("training/configs/lora_default.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path(".evalforge/checkpoints/dpo"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_dpo(args.dataset, args.config, args.output_dir, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
