"""Execute real small-scale PEFT/LoRA SFT and DPO post-training on CPU using exported EvalForge signals."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import yaml

from evalforge.evaluation.harness import EvaluationHarness
from evalforge.model_adapters.adapters import DeterministicDevAdapter
from evalforge.persistence.object_store import ObjectStore
from evalforge.synthetic_data.generator import SyntheticTaskGenerator
from evalforge.training_signals.pipeline import TrainingSignalPipeline


def run_real_cpu_post_training(
    config_path: Path = Path("training/configs/lora_cpu_small.yaml"),
    output_root: Path = Path(".evalforge/post_training_run"),
    report_path: Path = Path("benchmarks/post_training_results.json"),
) -> dict[str, Any]:
    """Run real PyTorch + PEFT LoRA SFT and DPO on exported verifiable training signals."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_name: str = cfg["model_name"]
    output_root.mkdir(parents=True, exist_ok=True)

    # 1. Generate verifiable evaluation outcomes & export validated SFT/DPO signals
    gen = SyntheticTaskGenerator(seed=2026, dataset_version="v1.0.0-posttrain")
    tasks = gen.generate_dataset(count=30)
    adapter = DeterministicDevAdapter(model_identifier="baseline-signal-source")
    harness = EvaluationHarness()
    outcomes = [harness.evaluate_task(t, adapter) for t in tasks]

    store = ObjectStore()
    bundle = TrainingSignalPipeline(store).build_and_export("post-train-cpu-001", outcomes)
    sft_path = store.resolve_uri(bundle.sft_uri)
    dpo_path = store.resolve_uri(bundle.dpo_uri)

    sft_rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    dpo_rows = [json.loads(line) for line in dpo_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Measure pre-training held-out NLL loss on 4 held-out SFT examples
    eval_slice = sft_rows[-4:]
    train_slice = sft_rows[:-4]

    def _mean_nll(model: Any, rows: list[dict[str, Any]]) -> float:
        model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for r in rows:
                text = f"### Instruction:\n{r['prompt']}\n\n### Solution:\n{r['completion']}"
                enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
                out = model(**enc, labels=enc["input_ids"])
                losses.append(float(out.loss.item()))
        return round(sum(losses) / max(len(losses), 1), 6)

    base_model = AutoModelForCausalLM.from_pretrained(model_name)
    pre_sft_eval_loss = _mean_nll(base_model, eval_slice)

    # 2. Execute real LoRA SFT
    peft_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        target_modules=cfg["lora"]["target_modules"],
        task_type="CAUSAL_LM",
    )
    sft_ds = Dataset.from_list(
        [
            {"text": f"### Instruction:\n{r['prompt']}\n\n### Solution:\n{r['completion']}"}
            for r in train_slice
        ]
    )
    sft_out_dir = output_root / "sft"
    sft_args = SFTConfig(
        output_dir=str(sft_out_dir),
        num_train_epochs=cfg["training"]["num_train_epochs"],
        per_device_train_batch_size=cfg["training"]["per_device_train_batch_size"],
        learning_rate=cfg["training"]["learning_rate"],
        seed=cfg["seed"],
        logging_steps=2,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
        max_seq_length=cfg["training"]["max_seq_length"],
    )
    t0 = time.perf_counter()
    sft_trainer = SFTTrainer(
        model=base_model,
        args=sft_args,
        train_dataset=sft_ds,
        processing_class=tokenizer,
        peft_config=peft_cfg,
    )
    sft_res = sft_trainer.train()
    sft_duration_s = round(time.perf_counter() - t0, 3)
    sft_ckpt = sft_out_dir / "lora_checkpoint"
    sft_trainer.save_model(str(sft_ckpt))
    post_sft_eval_loss = _mean_nll(sft_trainer.model, eval_slice)

    # 3. Execute real LoRA DPO on exported preference pairs
    dpo_summary: dict[str, Any] = {"executed": False, "pair_count": len(dpo_rows)}
    if len(dpo_rows) >= 2:
        dpo_base = AutoModelForCausalLM.from_pretrained(model_name)
        dpo_ds = Dataset.from_list(
            [
                {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
                for r in dpo_rows
            ]
        )
        dpo_out_dir = output_root / "dpo"
        dpo_args = DPOConfig(
            output_dir=str(dpo_out_dir),
            beta=cfg["dpo"]["beta"],
            num_train_epochs=2,
            per_device_train_batch_size=2,
            learning_rate=cfg["training"]["learning_rate"],
            seed=cfg["seed"],
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            use_cpu=True,
            max_length=128,
            max_prompt_length=64,
        )
        t1 = time.perf_counter()
        dpo_trainer = DPOTrainer(
            model=dpo_base,
            args=dpo_args,
            train_dataset=dpo_ds,
            processing_class=tokenizer,
            peft_config=peft_cfg,
        )
        dpo_res = dpo_trainer.train()
        dpo_duration_s = round(time.perf_counter() - t1, 3)
        dpo_ckpt = dpo_out_dir / "lora_checkpoint"
        dpo_trainer.save_model(str(dpo_ckpt))
        dpo_summary = {
            "executed": True,
            "pair_count": len(dpo_rows),
            "global_step": int(dpo_res.global_step),
            "training_loss": round(float(dpo_res.training_loss), 6),
            "duration_seconds": dpo_duration_s,
            "checkpoint_files": sorted(p.name for p in dpo_ckpt.iterdir()),
        }

    report = {
        "execution_mode": "real_cpu_small_model_lora_post_training",
        "hardware": "cpu_only_local_workstation",
        "base_model": model_name,
        "lora_config": cfg["lora"],
        "sft": {
            "executed": True,
            "train_examples": len(train_slice),
            "held_out_examples": len(eval_slice),
            "global_step": int(sft_res.global_step),
            "training_loss": round(float(sft_res.training_loss), 6),
            "pre_sft_held_out_loss": pre_sft_eval_loss,
            "post_sft_held_out_loss": post_sft_eval_loss,
            "held_out_loss_delta": round(post_sft_eval_loss - pre_sft_eval_loss, 6),
            "duration_seconds": sft_duration_s,
            "checkpoint_files": sorted(p.name for p in sft_ckpt.iterdir()),
        },
        "dpo": dpo_summary,
        "notes": [
            "Executed real PyTorch + Transformers + PEFT LoRA + TRL SFTTrainer and DPOTrainer weight updates on CPU.",
            "Uses sshleifer/tiny-gpt2 for reproducible workstation verification; not frontier-scale model training.",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_real_cpu_post_training(), indent=2))
