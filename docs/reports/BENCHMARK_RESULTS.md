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

## 7. Real Llama-Architecture Evaluation, SFT, DPO, RLVR GRPO & Bias Mitigation
Executed via `python scripts/run_llama_rlvr_experiment.py` ([benchmarks/llama_rlvr_post_training_comparison.json](../../benchmarks/llama_rlvr_post_training_comparison.json)) on `hf-internal-testing/tiny-random-LlamaForCausalLM` (`LlamaForCausalLM`, CPU verification run; not frontier-scale training):
- **Strict Train-Only Signals**: Only `VALIDATED` + `split == "train"` records entered SFT/DPO/GRPO; frozen held-out `eval` partition hashed with SHA-256.
- **LoRA SFT (`trl.SFTTrainer`)**: 12 steps, `train_loss: 10.300621`, `adapter_model.safetensors` saved.
- **LoRA DPO (`trl.DPOTrainer`)**: 6 preference pairs, `train_loss: 0.692946`, `adapter_model.safetensors` saved.
- **RLVR GRPO (`trl.GRPOTrainer` + `VerifiableRewardEngine`)**: 4 steps wired directly to `AutomatedGraderEngine` + `VerifiableRewardEngine`, `adapter_model.safetensors` saved.
- **Held-Out Checkpoint Comparison**: Baseline, SFT, DPO, and GRPO checkpoints evaluated on identical frozen held-out tasks (Pass@1, Pass@3, Wilson 95% CI, latency recorded; random-weight tiny model scores 0% as expected).
- **Real-Model Counterfactual Bias Mitigation**: Pre-mitigation `counterfactual_invariance_rate = 0.1667` (`bias_gate_passed: false`) → Post-mitigation (demographic attribute redaction before inference) `counterfactual_invariance_rate = 1.0000` (`bias_gate_passed: true`).

## 8. Genuine Ray 2.40.0 Remote Worker Scaling & Productivity Benchmark
Executed via `python scripts/run_ray_benchmark.py` ([benchmarks/ray_distributed_benchmark.json](../../benchmarks/ray_distributed_benchmark.json)) and `python scripts/run_productivity_benchmark.py` ([benchmarks/productivity_benchmark.json](../../benchmarks/productivity_benchmark.json)):
- **Ray Remote Workers (`backend_used: "ray_remote"`)**: 1 worker (cold start) 1.55 tasks/sec → 2 workers 8.76 tasks/sec → 4 workers **9.88 tasks/sec** (24/24 completed, 0 failed).
- **Recovery & Cancellation**: 2/2 injected transient failures recovered via retries (0 failed); 8/8 tasks cleanly cancelled before execution via cooperative `cancel_event`.
- **Independent Portfolio Productivity Benchmark**: Automated task + test-suite synthesis & sandbox verification generated and verified 12 tasks / 27 test cases at 100% functional pass rate in 2,351.56 ms (**195.96 ms/verified task**).
