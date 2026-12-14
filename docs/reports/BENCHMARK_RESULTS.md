# Benchmark Results Report

All measurements below were executed locally via `python scripts/run_benchmarks.py` and `python scripts/run_demo.py --count 60`. Raw JSON outputs are preserved in `benchmarks/local_benchmark_results.json` and `benchmarks/demo_output.json`.

**Execution Mode**: `deterministic_dev_local_benchmark` (explicitly labeled; no external LLM API calls or fabricated scores).  
**Host Hardware**: Windows 11, 8 logical CPUs, 31.4 GB RAM, CPU-only.

## 1. Synthetic Task Generation Throughput
- **Requested / Generated Tasks**: 1,000 / 1,000 unique tasks
- **Total Duration**: 812.91 ms
- **Measured Throughput**: **1,230.15 tasks/sec**
- **Difficulty Distribution**: Easy (265), Medium (254), Hard (242), Frontier (239)

## 2. Evaluation Taxonomy Coverage
- **Defined Subcategories**: 30 across 6 domains
- **Covered Subcategories**: **29 / 30 (96.67%)**

## 3. Reference Solution Verification
- **Sample Validated**: 60 / 60 (100% solvable, 0 rejected)
- **Duration**: 11,229.43 ms (includes isolated subprocess execution for Python tasks)

## 4. Contamination Detection (Seeded Ground Truth)
- **Scanned Tasks**: 62 (60 generated + 2 intentionally seeded exact/near duplicates)
- **Scan Duration**: 462.12 ms
- **Findings**: 1 exact duplicate, 25 near-duplicate template variants (MinHash LSH), 4 semantic matches (TF-IDF cosine), 30 total quarantined.

## 5. Distributed Multi-Worker Scaling & Transient Failure Recovery

| Workers | Tasks Completed | Failed | Retries Performed | Wall Time (ms) | Throughput (tasks/sec) | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 60 | 0 | 0 | 8,326.43 | 7.21 | 1.00x |
| 4 | 60 | 0 | 1 (recovered) | 3,939.33 | 15.23 | **2.11x** |

## 6. End-to-End Model Comparison Demo (`deterministic_dev`)
- **Baseline Pass Rate / Mean Reward**: 66.67% / 0.6925
- **Candidate Pass Rate / Mean Reward**: 78.79% / 0.7886
- **Overall Delta**: +12.12% pass rate, +0.0961 mean reward
- **Regressions Automatically Flagged**: `agentic_workflows` (-50.0%), `responsible_ai` (-20.0%) -> Release Gate blocked (`release_gate_passed: false`).
- **Training Signals Exported**: 33 SFT records, 11 DPO preference pairs, 33 GRPO reward records.

## 7. Pretrained Instruction-Following LLM Evaluation (`Qwen/Qwen2.5-0.5B-Instruct`), LoRA SFT/GRPO & Bias
Executed via `python scripts/run_pretrained_qwen_experiment.py` ([benchmarks/pretrained_qwen_rlvr_results.json](../../benchmarks/pretrained_qwen_rlvr_results.json)) on Apache-2.0 `Qwen/Qwen2.5-0.5B-Instruct` (CPU workstation verification):
- **Baseline Held-Out Evaluation (10 frozen tasks, SHA-256 `b9bb4b94...`)**: **70.0% Pass@1 (7/10)**, `mean_reward: 0.6833`, Wilson 95% CI `[0.3968, 0.8922]` (`reasoning`: 40.0% [2/5], `responsible_ai`: 100.0% [5/5]).
- **LoRA SFT (`trl.SFTTrainer`)**: 8 steps in 33.10s, training loss decreased every step (`5.1896 → 4.7754 → 4.3377 → 4.0311`), verified LoRA parameter update (`norm: 8.00293 → 8.02920`, `parameters_updated: true`), held-out `mean_reward` improved `0.6833 → 0.6874` while maintaining 70.0% Pass@1.
- **RLVR GRPO (`trl.GRPOTrainer` + `VerifiableRewardEngine`)**: Executed on CPU wired directly to `AutomatedGraderEngine` + `VerifiableRewardEngine` (note: with small CPU group sizes where all rollouts in a group score identically, GRPO group-relative advantage is mathematically 0; larger GPU group rollouts are required for sustained policy-gradient updates).
- **Real-Model Counterfactual Bias**: Achieved **100% counterfactual invariance (`1.0`)** and **`0.0` demographic parity gap** (`bias_gate_passed: true`) while preserving 70.0% overall accuracy and 100% Responsible AI accuracy.
- **Pipeline Verification Suite (`LlamaForCausalLM`)**: Full Baseline vs SFT vs DPO vs GRPO checkpoint pipeline also verified end-to-end in [benchmarks/llama_rlvr_post_training_comparison.json](../../benchmarks/llama_rlvr_post_training_comparison.json).

## 8. Genuine Ray 2.40.0 Remote Worker Scaling & Productivity Benchmark
Executed via `python scripts/run_ray_benchmark.py` ([benchmarks/ray_distributed_benchmark.json](../../benchmarks/ray_distributed_benchmark.json)) and `python scripts/run_productivity_benchmark.py` ([benchmarks/productivity_benchmark.json](../../benchmarks/productivity_benchmark.json)):
- **Ray Remote Workers (`backend_used: "ray_remote"`)**: 1 worker (cold start) 1.55 tasks/sec → 2 workers 8.76 tasks/sec → 4 workers **9.88 tasks/sec** (24/24 completed, 0 failed).
- **Recovery & Cancellation**: 2/2 injected transient failures recovered via retries (0 failed); 8/8 tasks cleanly cancelled before execution via cooperative `cancel_event`.
- **Independent Portfolio Productivity Benchmark**: Automated 4-worker parallel EvalForge workflow achieved a measured **1.75x speedup** over the sequential baseline (3,223.31 ms → 1,841.61 ms across 16 tasks / 36 generated test cases).
