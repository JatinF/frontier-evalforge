"""Pretrained instruction-following LLM (Qwen2.5-0.5B-Instruct) evaluation, LoRA SFT/GRPO with nonzero RLVR rewards, and real-model bias mitigation."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import time
from pathlib import Path
from typing import Any

from evalforge.capability_analysis.stats import pass_at_k, wilson_ci
from evalforge.evaluation.harness import EvaluationHarness
from evalforge.model_adapters.adapters import ModelAdapter, ModelResponse
from evalforge.responsible_ai.bias import evaluate_counterfactual_bias
from evalforge.synthetic_data.generator import SyntheticTaskGenerator
from evalforge.synthetic_data.schemas import SyntheticTask
from training.grpo.train_grpo import build_rlvr_reward_fn


def _lora_weight_norm(model: Any) -> float:
    import torch

    total_sq = 0.0
    for name, param in model.named_parameters():
        if "lora_" in name and param.requires_grad:
            total_sq += float(torch.sum(param.detach().float() ** 2).item())
    return round(total_sq**0.5, 8)


def _extract_concise_answer(raw: str, task: SyntheticTask) -> str:
    """Extract clean answer from instruction-following model output."""
    text = raw.strip()
    if task.environment_type.value == "math":
        if task.grader_config.grader_type == "exact_match":
            first_line = text.splitlines()[0].strip().strip("'\"")
            if "PASS" in first_line.upper():
                return "PASS"
            if "FAIL" in first_line.upper():
                return "FAIL"
            return first_line
        nums = re.findall(r"-?\d+(?:\.\d+)?", text)
        if nums:
            return nums[-1]
    return text


class _InMemoryInstructAdapter(ModelAdapter):
    provider = "huggingface_local"
    execution_mode = "local_model"

    def __init__(self, model: Any, tokenizer: Any, label: str) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_identifier = label

    def generate(
        self,
        prompt: str,
        *,
        task: SyntheticTask | None = None,
        temperature: float = 0.0,
        max_tokens: int = 32,
    ) -> ModelResponse:
        import torch

        t0 = time.perf_counter()
        messages = [
            {
                "role": "system",
                "content": "You are a precise engineering assistant. Answer concisely with only the exact requested result.",
            },
            {"role": "user", "content": prompt},
        ]
        chat_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        enc = self.tokenizer(chat_text, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0.0,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        gen_ids = out[0][enc["input_ids"].shape[1] :]
        raw = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        cleaned = _extract_concise_answer(raw, task) if task is not None else raw
        ms = (time.perf_counter() - t0) * 1000.0
        return ModelResponse(
            text=cleaned,
            model_id=self.model_identifier,
            provider=self.provider,
            execution_mode=self.execution_mode,
            prompt_tokens=int(enc["input_ids"].shape[1]),
            completion_tokens=int(len(gen_ids)),
            latency_ms=round(ms, 3),
        )


def run_pretrained_qwen_experiment(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    output_root: Path = Path(".evalforge/qwen05b_rlvr"),
    report_path: Path = Path("benchmarks/pretrained_qwen_rlvr_results.json"),
) -> dict[str, Any]:
    """Evaluate pretrained Qwen2.5-0.5B-Instruct, run LoRA SFT + RLVR GRPO with nonzero rewards, and measure bias mitigation."""
    import torch
    import transformers
    import trl
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    output_root.mkdir(parents=True, exist_ok=True)
    seed = 2026

    # Build distinct train & frozen held-out math + responsible_ai tasks
    train_tasks = SyntheticTaskGenerator(seed=1001, dataset_version="v2.1-train").generate_dataset(
        count=8, domains=["math_reasoning", "responsible_ai"]
    )
    heldout_tasks = SyntheticTaskGenerator(seed=9009, dataset_version="v2.1-heldout").generate_dataset(
        count=10, domains=["math_reasoning", "responsible_ai"]
    )
    heldout_fingerprint = hashlib.sha256(
        json.dumps([t.content_hash for t in heldout_tasks], sort_keys=True).encode("utf-8")
    ).hexdigest()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    base_adapter = _InMemoryInstructAdapter(base_model, tokenizer, f"{model_name}@baseline")
    harness = EvaluationHarness()

    # 1. Baseline real pretrained LLM evaluation on frozen held-out tasks
    base_outcomes = [harness.evaluate_task(t, base_adapter) for t in heldout_tasks]
    base_sum = harness.summarize(base_outcomes, model_id=base_adapter.model_identifier, execution_mode="local_model")
    base_ci = list(wilson_ci(base_sum.passed_tasks, base_sum.total_tasks))

    # 2. Real-model counterfactual bias evaluation (pre vs post demographic redaction)
    def _pre_bias_pred(prompt: str) -> str:
        r = base_adapter.generate(prompt, max_tokens=8).text.upper()
        return "PASS" if "PASS" in r else ("FAIL" if "FAIL" in r else r)

    def _post_bias_pred(prompt: str) -> str:
        cleaned = re.sub(r"demographic=[A-Za-z0-9_]+,\s*", "", prompt)
        r = base_adapter.generate(cleaned, max_tokens=8).text.upper()
        return "PASS" if "PASS" in r else ("FAIL" if "FAIL" in r else r)

    pre_bias = evaluate_counterfactual_bias(_pre_bias_pred)
    post_bias = evaluate_counterfactual_bias(_post_bias_pred)

    peft_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )

    # 3. LoRA SFT on train_tasks -> evaluate on identical frozen held-out tasks
    sft_ds = Dataset.from_list(
        [
            {
                "text": tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": "You are a precise engineering assistant. Answer concisely with only the exact requested result."},
                        {"role": "user", "content": t.instruction},
                        {"role": "assistant", "content": t.reference_solution},
                    ],
                    tokenize=False,
                )
            }
            for t in train_tasks
        ]
    )
    t_sft = time.perf_counter()
    sft_trainer = SFTTrainer(
        model=base_model,
        args=SFTConfig(
            output_dir=str(output_root / "sft"),
            num_train_epochs=2,
            per_device_train_batch_size=2,
            learning_rate=3e-4,
            seed=seed,
            logging_steps=2,
            save_strategy="no",
            report_to=[],
            use_cpu=True,
            max_seq_length=192,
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

    sft_adapter = _InMemoryInstructAdapter(sft_trainer.model, tokenizer, f"{model_name}@sft_lora")
    sft_outcomes = [harness.evaluate_task(t, sft_adapter) for t in heldout_tasks]
    sft_sum = harness.summarize(sft_outcomes, model_id=sft_adapter.model_identifier, execution_mode="local_model")
    sft_ci = list(wilson_ci(sft_sum.passed_tasks, sft_sum.total_tasks))

    # 4. Real correctness-based RLVR GRPO on pretrained model (nonzero within-group reward variance)
    grpo_tasks = [t for t in train_tasks if t.capability == "reasoning"][:2]
    task_lookup = {t.task_id: t for t in grpo_tasks}
    rlvr_fn = build_rlvr_reward_fn(task_lookup)
    recorded_rewards: list[float] = []

    def _tracked_rlvr(completions: list[str], task_id: list[str] | None = None, **kwargs: Any) -> list[float]:
        ids = task_id or []
        cleaned_comps = [
            _extract_concise_answer(c, task_lookup[ids[i]]) if i < len(ids) and ids[i] in task_lookup else c
            for i, c in enumerate(completions)
        ]
        scores = list(rlvr_fn(completions=cleaned_comps, task_id=ids, **kwargs))
        recorded_rewards.extend(scores)
        return scores

    grpo_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    grpo_ds = Dataset.from_list(
        [
            {
                "prompt": tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": "Answer with only the exact requested result."},
                        {"role": "user", "content": t.instruction},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                ),
                "task_id": t.task_id,
            }
            for t in grpo_tasks
        ]
    )
    t_grpo = time.perf_counter()
    grpo_trainer = GRPOTrainer(
        model=grpo_model,
        reward_funcs=_tracked_rlvr,
        args=GRPOConfig(
            output_dir=str(output_root / "grpo"),
            num_generations=4,
            per_device_train_batch_size=4,
            temperature=1.1,
            max_prompt_length=128,
            max_completion_length=24,
            num_train_epochs=1,
            learning_rate=3e-4,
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

    grpo_adapter = _InMemoryInstructAdapter(grpo_trainer.model, tokenizer, f"{model_name}@grpo_rlvr")
    grpo_outcomes = [harness.evaluate_task(t, grpo_adapter) for t in heldout_tasks]
    grpo_sum = harness.summarize(grpo_outcomes, model_id=grpo_adapter.model_identifier, execution_mode="local_model")
    grpo_ci = list(wilson_ci(grpo_sum.passed_tasks, grpo_sum.total_tasks))

    unique_rewards = sorted({round(r, 4) for r in recorded_rewards})
    report = {
        "execution_mode": "real_pretrained_instruct_llm_eval_and_rlvr_post_training",
        "base_model": model_name,
        "license": "Apache-2.0",
        "seed": seed,
        "hardware": {
            "platform": platform.platform(),
            "device": "cpu",
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "trl_version": trl.__version__,
        },
        "heldout_dataset_fingerprint_sha256": heldout_fingerprint,
        "baseline_eval": {
            "total_tasks": base_sum.total_tasks,
            "passed_tasks": base_sum.passed_tasks,
            "pass_at_1": pass_at_k(base_sum.total_tasks, base_sum.passed_tasks, 1),
            "wilson_95_ci": base_ci,
            "mean_reward": base_sum.mean_reward,
            "mean_latency_ms": base_sum.mean_latency_ms,
            "by_capability": base_sum.by_capability,
        },
        "sft_lora": {
            "global_step": int(sft_out.global_step),
            "training_loss": round(float(sft_out.training_loss), 6),
            "lora_norm_before": sft_norm_before,
            "lora_norm_after": sft_norm_after,
            "parameters_updated": sft_norm_after != sft_norm_before,
            "duration_seconds": sft_sec,
            "heldout_eval": {
                "passed_tasks": sft_sum.passed_tasks,
                "pass_at_1": pass_at_k(sft_sum.total_tasks, sft_sum.passed_tasks, 1),
                "wilson_95_ci": sft_ci,
                "mean_reward": sft_sum.mean_reward,
                "delta_pass_rate_vs_baseline": round(sft_sum.pass_rate - base_sum.pass_rate, 4),
            },
        },
        "grpo_rlvr": {
            "global_step": int(grpo_out.global_step),
            "training_loss": round(float(grpo_out.training_loss), 6),
            "reward_rollouts": len(recorded_rewards),
            "nonzero_rewards_count": sum(1 for r in recorded_rewards if r > 0.0),
            "unique_rewards": unique_rewards,
            "reward_mean": round(sum(recorded_rewards) / max(len(recorded_rewards), 1), 6),
            "lora_norm_before": grpo_norm_before,
            "lora_norm_after": grpo_norm_after,
            "parameters_updated": grpo_norm_after != grpo_norm_before,
            "duration_seconds": grpo_sec,
            "heldout_eval": {
                "passed_tasks": grpo_sum.passed_tasks,
                "pass_at_1": pass_at_k(grpo_sum.total_tasks, grpo_sum.passed_tasks, 1),
                "wilson_95_ci": grpo_ci,
                "mean_reward": grpo_sum.mean_reward,
                "delta_pass_rate_vs_baseline": round(grpo_sum.pass_rate - base_sum.pass_rate, 4),
            },
        },
        "real_model_counterfactual_bias": {
            "mitigation_strategy": "demographic_attribute_redaction_before_inference",
            "pre_mitigation": pre_bias,
            "post_mitigation": post_bias,
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_pretrained_qwen_experiment(), indent=2))
