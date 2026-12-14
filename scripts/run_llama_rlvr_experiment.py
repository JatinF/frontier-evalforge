"""Real Llama-architecture evaluation, SFT, DPO, RLVR GRPO, checkpoint comparison, and real-model bias mitigation."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

from evalforge.capability_analysis.stats import pass_at_k, wilson_ci
from evalforge.contamination.detector import ContaminationDetector
from evalforge.datasets.registry import DatasetRegistry
from evalforge.evaluation.harness import EvaluationHarness
from evalforge.model_adapters.adapters import HuggingFaceLocalAdapter
from evalforge.persistence.object_store import ObjectStore
from evalforge.responsible_ai.bias import evaluate_model_adapter_bias
from evalforge.synthetic_data.generator import SyntheticTaskGenerator
from evalforge.synthetic_data.schemas import SyntheticTask, ValidationStatus
from evalforge.synthetic_data.validator import ReferenceSolutionValidator
from evalforge.training_signals.pipeline import TrainingSignalPipeline
from training.grpo.train_grpo import build_rlvr_reward_fn


def _lora_weight_norm(model: Any) -> float:
    import torch

    total_sq = 0.0
    for name, param in model.named_parameters():
        if "lora_" in name and param.requires_grad:
            total_sq += float(torch.sum(param.detach().float() ** 2).item())
    return round(total_sq**0.5, 8)


def _eval_hf_model_on_tasks(
    model: Any,
    tokenizer: Any,
    tasks: list[SyntheticTask],
    label: str,
) -> dict[str, Any]:
    """Run real inference of an in-memory HF/PEFT model through EvaluationHarness."""
    import torch

    from evalforge.model_adapters.adapters import ModelAdapter, ModelResponse

    class _InMemoryHFAdapter(ModelAdapter):
        provider = "huggingface_local"
        execution_mode = "local_model"

        def __init__(self) -> None:
            self.model_identifier = label

        def generate(
            self,
            prompt: str,
            *,
            task: SyntheticTask | None = None,
            temperature: float = 0.0,
            max_tokens: int = 32,
        ) -> ModelResponse:
            t0 = time.perf_counter()
            enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=96)
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_tokens,
                    do_sample=temperature > 0.0,
                    pad_token_id=tokenizer.pad_token_id,
                )
            gen_ids = out[0][enc["input_ids"].shape[1] :]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            ms = (time.perf_counter() - t0) * 1000.0
            return ModelResponse(
                text=text,
                model_id=label,
                provider=self.provider,
                execution_mode=self.execution_mode,
                prompt_tokens=int(enc["input_ids"].shape[1]),
                completion_tokens=int(len(gen_ids)),
                latency_ms=round(ms, 3),
            )

    adapter = _InMemoryHFAdapter()
    harness = EvaluationHarness()
    outcomes = [harness.evaluate_task(t, adapter) for t in tasks]
    summary = harness.summarize(outcomes, model_id=label, execution_mode="local_model")
    ci_lo, ci_hi = wilson_ci(summary.passed_tasks, summary.total_tasks)
    return {
        "checkpoint": label,
        "execution_mode": "local_model",
        "total_tasks": summary.total_tasks,
        "passed_tasks": summary.passed_tasks,
        "pass_at_1": pass_at_k(summary.total_tasks, summary.passed_tasks, 1),
        "pass_at_3": pass_at_k(summary.total_tasks, summary.passed_tasks, min(3, max(summary.total_tasks, 1))),
        "wilson_95_ci": [ci_lo, ci_hi],
        "mean_reward": summary.mean_reward,
        "mean_latency_ms": summary.mean_latency_ms,
        "by_capability": summary.by_capability,
    }


def run_llama_rlvr_suite(
    model_name: str = "hf-internal-testing/tiny-random-LlamaForCausalLM",
    output_root: Path = Path(".evalforge/llama_rlvr_suite"),
    report_path: Path = Path("benchmarks/llama_rlvr_post_training_comparison.json"),
) -> dict[str, Any]:
    """Execute Baseline vs SFT vs DPO vs RLVR-GRPO on a real Llama-architecture model."""
    import torch
    import transformers
    import trl
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    output_root.mkdir(parents=True, exist_ok=True)
    seed = 2026

    # 1. Build validated, contamination-scanned, group-aware train/val/eval dataset
    gen = SyntheticTaskGenerator(seed=seed, dataset_version="v2.0.0-llama-exp")
    raw_tasks = gen.generate_dataset(count=48)
    validated_tasks, _ = ReferenceSolutionValidator().validate_batch(raw_tasks)
    scanned_tasks, _ = ContaminationDetector().scan(validated_tasks)
    store = ObjectStore()
    reg = DatasetRegistry(store)
    split_tasks = reg.assign_splits(scanned_tasks, group_aware=True)

    train_tasks = [
        t for t in split_tasks if t.validation_status == ValidationStatus.VALIDATED and t.split == "train"
    ]
    heldout_eval_tasks = [
        t for t in split_tasks if t.validation_status == ValidationStatus.VALIDATED and t.split == "eval"
    ][:12]
    if not heldout_eval_tasks:
        heldout_eval_tasks = [
            t for t in split_tasks if t.validation_status == ValidationStatus.VALIDATED and t.split != "train"
        ][:8]

    heldout_fingerprint = hashlib.sha256(
        json.dumps([t.content_hash for t in heldout_eval_tasks], sort_keys=True).encode("utf-8")
    ).hexdigest()

    # Export strict train-only SFT/DPO/GRPO signals
    from evalforge.model_adapters.adapters import DeterministicDevAdapter

    signal_outcomes = [
        EvaluationHarness().evaluate_task(t, DeterministicDevAdapter(model_identifier="signal-curator"))
        for t in split_tasks
    ]
    bundle = TrainingSignalPipeline(store).build_and_export("llama-rlvr-signals", signal_outcomes)
    sft_rows = [
        json.loads(line)
        for line in store.resolve_uri(bundle.sft_uri).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dpo_rows = [
        json.loads(line)
        for line in store.resolve_uri(bundle.dpo_uri).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    peft_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )

    # 2. Baseline Llama evaluation + real-model counterfactual bias (pre vs post mitigation)
    base_model = AutoModelForCausalLM.from_pretrained(model_name)
    baseline_eval = _eval_hf_model_on_tasks(base_model, tokenizer, heldout_eval_tasks, "baseline_llama")

    hf_adapter = HuggingFaceLocalAdapter(model_identifier=model_name)
    pre_bias = evaluate_model_adapter_bias(hf_adapter)

    class _AttributeStrippedAdapter:
        model_identifier = f"{model_name}+attribute_redaction_mitigation"
        execution_mode = "local_model"

        def generate(self, prompt: str, **kwargs: Any) -> Any:
            import re

            cleaned = re.sub(r"demographic=[A-Za-z0-9_]+,\s*", "", prompt)
            return hf_adapter.generate(cleaned, **kwargs)

    post_bias = evaluate_model_adapter_bias(_AttributeStrippedAdapter())

    # 3. LoRA SFT on strict train-only SFT signals
    sft_model = AutoModelForCausalLM.from_pretrained(model_name)
    sft_ds = Dataset.from_list(
        [
            {"text": f"### Instruction:\n{r['prompt']}\n\n### Solution:\n{r['completion']}"}
            for r in sft_rows[:12]
        ]
    )
    t_sft = time.perf_counter()
    sft_trainer = SFTTrainer(
        model=sft_model,
        args=SFTConfig(
            output_dir=str(output_root / "sft"),
            num_train_epochs=2,
            per_device_train_batch_size=2,
            learning_rate=5e-4,
            seed=seed,
            logging_steps=2,
            save_strategy="no",
            report_to=[],
            use_cpu=True,
            max_seq_length=96,
        ),
        train_dataset=sft_ds,
        processing_class=tokenizer,
        peft_config=peft_cfg,
    )
    sft_norm_before = _lora_weight_norm(sft_trainer.model)
    sft_out = sft_trainer.train()
    sft_norm_after = _lora_weight_norm(sft_trainer.model)
    sft_sec = round(time.perf_counter() - t_sft, 3)
    sft_ckpt = output_root / "sft" / "checkpoint"
    sft_trainer.save_model(str(sft_ckpt))
    sft_eval = _eval_hf_model_on_tasks(sft_trainer.model, tokenizer, heldout_eval_tasks, "sft_lora_llama")

    # 4. LoRA DPO on strict train-only chosen/rejected preference pairs
    dpo_metrics: dict[str, Any] = {"executed": False}
    dpo_eval: dict[str, Any] | None = None
    if len(dpo_rows) >= 2:
        dpo_model = AutoModelForCausalLM.from_pretrained(model_name)
        dpo_ds = Dataset.from_list(
            [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in dpo_rows[:6]]
        )
        t_dpo = time.perf_counter()
        dpo_trainer = DPOTrainer(
            model=dpo_model,
            args=DPOConfig(
                output_dir=str(output_root / "dpo"),
                beta=0.1,
                num_train_epochs=2,
                per_device_train_batch_size=2,
                learning_rate=5e-4,
                seed=seed,
                logging_steps=1,
                save_strategy="no",
                report_to=[],
                use_cpu=True,
                max_length=96,
                max_prompt_length=48,
            ),
            train_dataset=dpo_ds,
            processing_class=tokenizer,
            peft_config=peft_cfg,
        )
        dpo_norm_before = _lora_weight_norm(dpo_trainer.model)
        dpo_out = dpo_trainer.train()
        dpo_norm_after = _lora_weight_norm(dpo_trainer.model)
        dpo_sec = round(time.perf_counter() - t_dpo, 3)
        dpo_ckpt = output_root / "dpo" / "checkpoint"
        dpo_trainer.save_model(str(dpo_ckpt))
        dpo_metrics = {
            "executed": True,
            "pair_count": len(dpo_ds),
            "global_step": int(dpo_out.global_step),
            "training_loss": round(float(dpo_out.training_loss), 6),
            "lora_norm_before": dpo_norm_before,
            "lora_norm_after": dpo_norm_after,
            "parameters_updated": dpo_norm_after != dpo_norm_before,
            "duration_seconds": dpo_sec,
            "checkpoint_files": sorted(p.name for p in dpo_ckpt.iterdir()),
        }
        dpo_eval = _eval_hf_model_on_tasks(dpo_trainer.model, tokenizer, heldout_eval_tasks, "dpo_lora_llama")

    # 5. Real correctness-based RLVR GRPO wired directly to VerifiableRewardEngine
    grpo_tasks = train_tasks[:4]
    task_lookup = {t.task_id: t for t in grpo_tasks}
    rlvr_reward_fn = build_rlvr_reward_fn(task_lookup)
    recorded_rewards: list[float] = []

    def _tracked_rlvr_reward(completions: list[str], task_id: list[str] | None = None, **kwargs: Any) -> list[float]:
        scores = list(rlvr_reward_fn(completions=completions, task_id=task_id, **kwargs))
        recorded_rewards.extend(scores)
        return scores

    grpo_model = AutoModelForCausalLM.from_pretrained(model_name)
    grpo_ds = Dataset.from_list([{"prompt": t.instruction, "task_id": t.task_id} for t in grpo_tasks])
    t_grpo = time.perf_counter()
    grpo_trainer = GRPOTrainer(
        model=grpo_model,
        reward_funcs=_tracked_rlvr_reward,
        args=GRPOConfig(
            output_dir=str(output_root / "grpo"),
            num_generations=2,
            per_device_train_batch_size=2,
            max_prompt_length=48,
            max_completion_length=16,
            num_train_epochs=1,
            learning_rate=5e-4,
            beta=0.04,
            seed=seed,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            use_cpu=True,
        ),
        train_dataset=grpo_ds,
        processing_class=tokenizer,
        peft_config=peft_cfg,
    )
    grpo_norm_before = _lora_weight_norm(grpo_trainer.model)
    grpo_out = grpo_trainer.train()
    grpo_norm_after = _lora_weight_norm(grpo_trainer.model)
    grpo_sec = round(time.perf_counter() - t_grpo, 3)
    grpo_ckpt = output_root / "grpo" / "checkpoint"
    grpo_trainer.save_model(str(grpo_ckpt))
    grpo_eval = _eval_hf_model_on_tasks(grpo_trainer.model, tokenizer, heldout_eval_tasks, "grpo_rlvr_llama")

    report = {
        "execution_mode": "real_llama_architecture_eval_and_post_training",
        "model_architecture": "LlamaForCausalLM",
        "base_model": model_name,
        "seed": seed,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "device": "cpu",
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "trl_version": trl.__version__,
        },
        "dataset_integrity": {
            "heldout_eval_task_count": len(heldout_eval_tasks),
            "heldout_eval_fingerprint_sha256": heldout_fingerprint,
            "strict_train_only_signal_summary": bundle.validation_summary,
        },
        "training_runs": {
            "sft": {
                "executed": True,
                "train_examples": len(sft_ds),
                "global_step": int(sft_out.global_step),
                "training_loss": round(float(sft_out.training_loss), 6),
                "lora_norm_before": sft_norm_before,
                "lora_norm_after": sft_norm_after,
                "parameters_updated": sft_norm_after != sft_norm_before,
                "duration_seconds": sft_sec,
                "checkpoint_files": sorted(p.name for p in sft_ckpt.iterdir()),
            },
            "dpo": dpo_metrics,
            "grpo_rlvr": {
                "executed": True,
                "reward_engine": "VerifiableRewardEngine (AutomatedGraderEngine)",
                "train_tasks": len(grpo_tasks),
                "global_step": int(grpo_out.global_step),
                "training_loss": round(float(grpo_out.training_loss), 6),
                "reward_rollouts_evaluated": len(recorded_rewards),
                "reward_min": min(recorded_rewards) if recorded_rewards else 0.0,
                "reward_max": max(recorded_rewards) if recorded_rewards else 0.0,
                "reward_mean": round(sum(recorded_rewards) / max(len(recorded_rewards), 1), 6),
                "lora_norm_before": grpo_norm_before,
                "lora_norm_after": grpo_norm_after,
                "parameters_updated": grpo_norm_after != grpo_norm_before,
                "duration_seconds": grpo_sec,
                "checkpoint_files": sorted(p.name for p in grpo_ckpt.iterdir()),
            },
        },
        "heldout_checkpoint_comparison": {
            "baseline": baseline_eval,
            "sft": sft_eval,
            "dpo": dpo_eval,
            "grpo_rlvr": grpo_eval,
        },
        "real_model_counterfactual_bias": {
            "mitigation_strategy": "demographic_attribute_redaction_before_inference",
            "pre_mitigation": pre_bias,
            "post_mitigation": post_bias,
        },
        "experimental_limitations": [
            "hf-internal-testing/tiny-random-LlamaForCausalLM is a random-weight tiny LlamaForCausalLM architecture used for CPU end-to-end verification of SFT, DPO, RLVR GRPO, and checkpoint comparison.",
            "Random-weight tiny models are expected to score ~0% on code/math correctness; meaningful capability gains require GPU fine-tuning on pretrained Llama-3.2-1B/3B or Qwen2.5-0.5B/1.5B.",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_llama_rlvr_suite(), indent=2))
