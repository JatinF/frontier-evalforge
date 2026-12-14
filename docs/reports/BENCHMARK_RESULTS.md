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

## 7. Real Small-Model Post-Training Verification (CPU LoRA SFT + DPO)
Executed via `python scripts/run_post_training.py` (`benchmarks/post_training_results.json`) using PyTorch + Hugging Face Transformers + PEFT LoRA (`r=4`) + TRL on `sshleifer/tiny-gpt2` (CPU workstation verification; not frontier-scale training):
- **LoRA SFT (`trl.SFTTrainer`)**: 26 train examples, 39 gradient steps in **4.438s**, `training_loss: 10.824055`, held-out NLL `10.827966 → 10.827962` (`delta: -4e-06`), saved `adapter_model.safetensors`.
- **LoRA DPO (`trl.DPOTrainer`)**: 10 exported chosen/rejected preference pairs, 10 gradient steps in **2.071s**, `training_loss: 0.693144`, saved `adapter_model.safetensors`.
