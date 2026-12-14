# Evaluation, RLVR, and Contamination Methodology

## 1. Verifiable Evaluation Methodology

Frontier EvalForge evaluates models across 6 Gymnasium-compatible verifiable environments (`evalforge/environments/envs.py`):
- **Python**: Isolated subprocess execution against structured unit-test fixtures.
- **Java**: `javac`/`java` execution when JDK 21 is present, with an explicitly labeled static verifier fallback (`static_verifier_no_jdk`) on hosts without JDK, plus standalone Maven JUnit runner (`java-runner/`).
- **SQL**: In-memory SQLite fixtures with `PRAGMA query_only = ON` and DDL/DML regex rejection, comparing result rows against verified reference SQL.
- **Math**: SymPy symbolic and numerical equivalence within configurable tolerance (`1e-5`).
- **Tool-Use**: Strict JSON schema and argument verification executed against `EvalForgeMCPServer`.
- **Agentic Workflow**: Multi-step tool execution, intermediate state transitions, and final answer verification with episode replay logs (never capturing private chain-of-thought).

## 2. Reinforcement Learning with Verifiable Rewards (RLVR)

`VerifiableRewardEngine` (`evalforge/rewards/engine.py`) separates trusted reward computation from untrusted candidate execution:
- **Constraint Gate**: Any security violation, timeout, or output-byte overflow immediately yields `min_reward` (`0.0`).
- **Correctness Dominance**: When `require_mandatory_correctness=True`, any failing solution is strictly capped at `min(0.45, correctness_score * 0.45)`, preventing efficiency or formatting from producing a passing reward.
- **Reproducibility**: Verified via Hypothesis property-based testing across randomized score/efficiency inputs (`tests/unit/test_core_engines.py`).

## 3. Contamination Detection Methodology

`ContaminationDetector` (`evalforge/contamination/detector.py`) applies four sequential checks:
1. **Exact Normalized Hash**: SHA-256 over canonicalized instruction + expected answer.
2. **MinHash LSH Near-Duplicate**: 3-gram word shingles with 128 permutations (`datasketch.MinHashLSH`, threshold `0.72`).
3. **TF-IDF Cosine Semantic Similarity**: Unigram + bigram TF-IDF vectors (`threshold=0.88`).
4. **Reference Benchmark Overlap**: Cross-corpus TF-IDF cosine comparison against held-out reference suites (`threshold=0.80`).

**Explicit Limitation**: Contamination detection operates strictly over datasets and reference corpora registered with EvalForge. It cannot certify absence of overlap with proprietary third-party pretraining corpora.

## 4. Responsible AI & Release Gates

`ResponsibleAIController` (`evalforge/responsible_ai/controls.py`) enforces PII detection/redaction (email, SSN, phone), prompt-injection signature detection, approved open-source dataset licensing (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC-BY-4.0`), and minimum pass-rate release gates. Regex PII and synthetic fairness probes are documented as practical engineering baselines, not regulatory compliance proof.
