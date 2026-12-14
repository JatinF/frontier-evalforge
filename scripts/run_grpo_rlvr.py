"""Execute real small-model inference evaluation + correctness-based RLVR GRPO on CPU."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from evalforge.evaluation.harness import EvaluationHarness
from evalforge.model_adapters.adapters import HuggingFaceLocalAdapter
from evalforge.responsible_ai.bias import evaluate_model_adapter_bias
from evalforge.synthetic_data.generator import SyntheticTaskGenerator
from training.grpo.train_grpo import build_rlvr_reward_fn


def run_real_llm_eval_and_grpo(
    model_name: str = "sshleifer/tiny-gpt2",
    output_dir: Path = Path(".evalforge/grpo_rlvr_run"),
    report_path: Path = Path("benchmarks/real_llm_eval_and_grpo.json"),
) -> dict[str, Any]:
    """Run real open-weight HF inference through EvaluationHarness + correctness-based GRPO."""
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    output_dir.mkdir(parents=True, exist_ok=True)
    gen = SyntheticTaskGenerator(seed=303, dataset_version="v1.0.0-real-eval")
    tasks = gen.generate_dataset(count=6, domains=["math_reasoning", "responsible_ai"])

    # 1. Baseline real HuggingFaceLocalAdapter inference through EvaluationHarness
    hf_adapter = HuggingFaceLocalAdapter(model_identifier=model_name)
    harness = EvaluationHarness()
    t0 = time.perf_counter()
    baseline_outcomes = [harness.evaluate_task(t, hf_adapter) for t in tasks]
    baseline_summary = harness.summarize(
        baseline_outcomes, model_id=model_name, execution_mode=hf_adapter.execution_mode
    )
    eval_sec = round(time.perf_counter() - t0, 3)

    # 2. Counterfactual bias check on the actual HF model adapter
    bias_report = evaluate_model_adapter_bias(hf_adapter)

    # 3. Real correctness-based RLVR GRPO training wired directly to VerifiableRewardEngine
    task_lookup = {t.task_id: t for t in tasks}
    rlvr_reward = build_rlvr_reward_fn(task_lookup)
    ds = Dataset.from_list([{"prompt": t.instruction, "task_id": t.task_id} for t in tasks])
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)

    peft_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=["c_attn"],
        task_type="CAUSAL_LM",
    )
    grpo_cfg = GRPOConfig(
        output_dir=str(output_dir),
        num_generations=2,
        per_device_train_batch_size=2,
        max_prompt_length=64,
        max_completion_length=24,
        num_train_epochs=1,
        learning_rate=5e-4,
        beta=0.04,
        seed=42,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
    )
    t1 = time.perf_counter()
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=rlvr_reward,
        args=grpo_cfg,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=peft_cfg,
    )
    train_res = trainer.train()
    grpo_sec = round(time.perf_counter() - t1, 3)
    ckpt_dir = output_dir / "grpo_lora_checkpoint"
    trainer.save_model(str(ckpt_dir))

    report = {
        "execution_mode": "real_local_model_eval_and_rlvr_grpo",
        "hardware": "cpu_only_local_workstation",
        "base_model": model_name,
        "baseline_local_model_eval": {
            "total_tasks": baseline_summary.total_tasks,
            "passed_tasks": baseline_summary.passed_tasks,
            "pass_rate": baseline_summary.pass_rate,
            "mean_reward": baseline_summary.mean_reward,
            "mean_latency_ms": baseline_summary.mean_latency_ms,
            "duration_seconds": eval_sec,
        },
        "counterfactual_bias_on_model": bias_report,
        "rlvr_grpo_training": {
            "executed": True,
            "reward_engine": "VerifiableRewardEngine (AutomatedGraderEngine)",
            "global_step": int(train_res.global_step),
            "training_loss": round(float(train_res.training_loss), 6),
            "duration_seconds": grpo_sec,
            "checkpoint_files": sorted(p.name for p in ckpt_dir.iterdir()),
        },
        "notes": [
            "Real HuggingFaceLocalAdapter inference executed through EvaluationHarness.",
            "Real TRL GRPOTrainer executed using VerifiableRewardEngine correctness rewards (not non-empty heuristics).",
            "sshleifer/tiny-gpt2 is a random-weight tiny model used for CPU pipeline verification, not frontier capability benchmarking.",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_real_llm_eval_and_grpo(), indent=2))
