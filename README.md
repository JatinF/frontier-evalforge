# Frontier EvalForge

**Verifiable AI Training, Reinforcement Learning & Evaluation Infrastructure**

[![CI](https://github.com/JatinF/frontier-evalforge/actions/workflows/ci.yml/badge.svg)](https://github.com/JatinF/frontier-evalforge/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](pyproject.toml)

Frontier EvalForge is a modular, production-oriented reference platform demonstrating how engineering infrastructure systematically evaluates and improves large language models through verifiable reinforcement learning environments, deterministic rewards (RLVR), synthetic task generation, contamination detection, distributed execution, and closed-loop post-training signal generation.

---

## Architecture

### Interactive System Diagram (Mermaid)

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': 'transparent', 'primaryColor': '#1e293b', 'primaryTextColor': '#f8fafc', 'primaryBorderColor': '#38bdf8', 'lineColor': '#94a3b8', 'secondaryColor': '#0f172a', 'tertiaryColor': 'transparent'}}}%%
flowchart TB
    subgraph K8S["Kubernetes Deployment Boundary (AWS EKS / Local)"]
        direction TB

        subgraph PRES["1. Presentation Layer"]
            direction LR
            DASH["React + TypeScript Dashboard<br/>(11 Live Views • Recharts)"]
            CLI["Typer CLI<br/>(evalforge)"]
            API_CLI["REST / OpenAPI Clients<br/>(Pydantic v2 • /docs)"]
        end

        subgraph CTRL["2. Trusted Control Plane (FastAPI)"]
            direction LR
            AUTH["JWT Auth & RBAC<br/>(PBKDF2 • Audit Trail)"]
            ADAPT["Model Adapters<br/>(Det-Dev • HF/Llama • OpenAI • Anthropic)"]
            REG["Dataset Registry<br/>(SHA-256 • Group-Aware Splits)"]
            JOBS["Durable Job Control<br/>(Leases • Cancel • Idempotency)"]
        end

        subgraph ORCH["3. AI Orchestration & Data Quality"]
            direction LR
            SYNTH["Synthetic Task Engine<br/>(10 Domains • 4 Difficulties)"]
            TAX["Taxonomy Engine<br/>(30 Subcategories)"]
            CONTAM["Contamination Gate<br/>(SHA-256 • MinHash LSH • TF-IDF)"]
            LG["LangGraph Orchestrator<br/>(Stateful Budgets & Traces)"]
            MCP["MCP Tool Server<br/>(Typed • Least-Privilege RBAC)"]
        end

        subgraph SANDBOX["4. UNTRUSTED EXECUTION BOUNDARY (Docker / Optional gVisor • Fail-Closed)"]
            direction LR
            WORKERS["Persistent Distributed Workers<br/>(Ray Remote / Bounded Pool • Retry)"]
            ENVS["6 Verifiable Gymnasium RL Environments<br/>Python Sandbox • Java Runner • Read-Only SQL<br/>Safe Math Parser • MCP Tool-Use • Agentic"]
        end

        subgraph TRUSTED["5. TRUSTED EVALUATION, RLVR REWARD & POST-TRAINING"]
            direction LR
            GRADERS["Independent Graders & Calibration<br/>(Parent-Side Expected Answer Isolation)"]
            REWARD["Verifiable Reward Engine (RLVR)<br/>(Correctness-Dominated • Hypothesis-Tested)"]
            SIGNALS["Training Signal Export<br/>(Held-Out Excluded • SFT • DPO • GRPO)"]
            TRAIN["PEFT / LoRA Trainers<br/>(TRL SFT • DPO • RLVR GRPO)"]
            GAPS["Capability Analyzer & Pass@k Stats<br/>(Baseline vs Candidate Δ • Regression Gate)"]
        end

        subgraph DATA["6. Data & Artifact Plane"]
            direction LR
            PG["PostgreSQL / SQLite<br/>(SQLAlchemy 2.0 • Alembic)"]
            REDIS["Redis (Optional)<br/>(Cache & Queue)"]
            OBJ["Immutable Object Store / MinIO / S3<br/>(Write-Once SHA-256 • Checkpoints)"]
        end

        subgraph GOV["7. Governance, Responsible AI & Observability"]
            direction LR
            OBS["OpenTelemetry • Prometheus<br/>Grafana • MLflow"]
            RAI["Responsible AI & Bias Gate<br/>(PII • Prompt-Injection • Counterfactual Bias)"]
            CICD["CI/CD & IaC<br/>(Docker • Helm • Terraform • GitHub Actions)"]
        end

        PRES -->|"REST / JWT"| CTRL
        CTRL <--> ORCH
        CTRL -->|"Untrusted Dispatch"| SANDBOX
        WORKERS --> ENVS
        SANDBOX -->|"Outputs Only"| TRUSTED
        GRADERS --> REWARD --> SIGNALS --> TRAIN
        REWARD --> GAPS
        GAPS -->|"Closed-Loop Targeted Tasks"| ORCH
        SANDBOX -->|"State & Artifacts"| DATA
        TRUSTED -->|"Traces & Gate Checks"| GOV
    end

    style K8S fill:none,stroke:#64748b,stroke-width:2px,stroke-dasharray: 8 4
    style PRES fill:none,stroke:#38bdf8,stroke-width:2px
    style CTRL fill:none,stroke:#818cf8,stroke-width:2px
    style ORCH fill:none,stroke:#a78bfa,stroke-width:2px
    style SANDBOX fill:none,stroke:#ef4444,stroke-width:3px,stroke-dasharray: 8 4
    style TRUSTED fill:none,stroke:#10b981,stroke-width:3px
    style DATA fill:none,stroke:#f59e0b,stroke-width:2px
    style GOV fill:none,stroke:#06b6d4,stroke-width:2px
```

### Architecture Diagram (Transparent SVG / Excalidraw)

![Frontier EvalForge Architecture](docs/architecture/frontier-evalforge.svg)

Editable Excalidraw source: [docs/architecture/frontier-evalforge.excalidraw](docs/architecture/frontier-evalforge.excalidraw)

---

## Problem Statement

Most AI application repositories treat models as static black-box APIs. Frontier model improvement requires the opposite: **evaluation and training infrastructure** capable of generating solvable targeted tasks, preventing train/eval contamination, executing untrusted model outputs inside isolated environments, computing tamper-resistant verifiable rewards, diagnosing capability regressions, and exporting validated SFT/DPO/GRPO training signals.

## Key Engineering Capabilities

- **Synthetic Task Generation (10 Domains, 4 Difficulties)**: Deterministic template engine (credential-free) + model-adapter interface generating parameterized tasks across Python algorithms, debugging, data transformation, backend idempotency, Java, SQL, math, tool selection, tool arguments, multi-step agentic workflows, and Responsible AI.
- **Reference Solution Verification**: Every generated task is executed against its reference solution before dataset promotion.
- **Evaluation Taxonomy Engine (30 Subcategories)**: Hierarchical coverage tracking across Software Engineering, Reasoning, Tool Usage, Agentic Workflows, Data Engineering, and Responsible AI with underrepresented capability detection.
- **4-Layer Contamination Detection**: Canonical SHA-256 exact hash, 128-permutation MinHash LSH, TF-IDF cosine semantic similarity, and external benchmark overlap with automated quarantine.
- **6 Gymnasium-Compatible Verifiable RL Environments**: Python (isolated subprocess sandbox), Java (JDK / static verifier + Maven JUnit runner), SQL (read-only SQLite fixtures), Math (SymPy symbolic equivalence), Tool-Use (MCP server), and Agentic Workflows (multi-step episode replay).
- **Correctness-Dominated RLVR Reward Engine**: Physically separated from candidate execution; failed or constraint-violating solutions are strictly capped below passing thresholds (verified via Hypothesis property tests).
- **LangGraph Orchestration & MCP Tool Server**: Stateful multi-stage improvement graph (`generate -> validate -> contamination -> evaluate -> targeted_curation`) and least-privilege typed MCP tools (`calculator`, `dataset_stats`, `pii_scanner`).
- **Distributed Multi-Worker Execution**: Bounded concurrency with backpressure, worker telemetry, transient failure retry/recovery, and optional Ray cluster backend.
- **Training Signal Pipeline & Post-Training**: Exports validated SFT, DPO chosen/rejected pairs, and GRPO reward datasets (JSONL & Parquet) with reproducible TRL + PEFT LoRA training entrypoints.
- **React + TypeScript Control Plane Dashboard**: 11 live API-driven views (Overview, Model Comparison, Capability Heatmap, Dataset Explorer, Contamination Analysis, Evaluation Explorer, Agent Trajectories, Reward Analytics, Training Experiments, Responsible AI, Infrastructure) — zero hardcoded metrics.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Control Plane & API | Python 3.12, FastAPI, Pydantic v2, SQLAlchemy 2.0, Alembic, PyJWT |
| AI & Agent Orchestration | LangGraph, Model Context Protocol (MCP), OpenAI / Anthropic / Local HF Adapters |
| RL & Post-Training | Gymnasium, SymPy, Hugging Face TRL (SFT / DPO / GRPO), PEFT LoRA |
| Data & Contamination | PostgreSQL / SQLite, MinIO / Local Content-Addressed Object Store, PyArrow, Parquet, `datasketch` MinHash LSH, `scikit-learn` TF-IDF |
| Multi-Language Runner | Isolated Python Subprocess Sandbox, Java 21 + Maven + JUnit 5 (`java-runner/`) |
| Frontend | React 18, TypeScript, Vite, Recharts, Vitest |
| Observability & Infra | OpenTelemetry, Prometheus, Grafana, MLflow, Docker Compose, Kubernetes, Helm, Terraform (AWS EKS), GitHub Actions |

---

## Quickstart (Local, Zero External Credentials Required)

```bash
# 1. Create virtual environment and install pinned dependencies
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run the complete 18-step end-to-end demonstration
python scripts/run_demo.py --count 60

# 3. Run the 1,000-task local benchmark & distributed scaling suite
python scripts/run_benchmarks.py

# 4. Start the FastAPI Control Plane
uvicorn apps.api.main:app --host 127.0.0.1 --port 8000 --reload

# 5. Start the React + TypeScript Dashboard (separate terminal)
cd apps/dashboard && npm install && npm run dev
```

OpenAPI interactive docs: `http://127.0.0.1:8000/docs`  
Dashboard UI: `http://127.0.0.1:5173`

---

## Measured Local Benchmark Results

All results below were measured locally via `python scripts/run_benchmarks.py` and `python scripts/run_demo.py --count 60` on Windows 11 (8 logical CPUs, 31.4 GB RAM, CPU-only) in explicitly labeled `deterministic_dev` mode. Full details: [docs/reports/BENCHMARK_RESULTS.md](docs/reports/BENCHMARK_RESULTS.md).

| Metric | Measured Result |
|---|---|
| Synthetic Task Generation (1,000 tasks) | **812.91 ms** (**1,230.15 tasks/sec**) |
| Taxonomy Coverage | **29 / 30 subcategories (96.67%)** across 4 difficulties |
| Reference Solution Validation | **60 / 60 (100% solvable, 0 rejected)** |
| Contamination Scan (62 tasks w/ seeded duplicates) | **462.12 ms** (exact + near + semantic quarantined) |
| 1-Worker Eval Throughput (60 tasks) | **7.21 tasks/sec** (8,326.4 ms) |
| 4-Worker Eval Throughput (60 tasks + 1 recovered failure) | **15.23 tasks/sec** (3,939.3 ms, **2.11x speedup**, **0 failed**) |
| Python Test Suite & Coverage | **26 / 26 passed**, **83% coverage**, 0 Ruff / 0 Mypy errors |
| Genuine Ray 2.40.0 Remote Workers | **`ray_remote` verified**: 9.88 tasks/sec (4 workers, 0 failures), 2/2 transient recoveries, 8/8 clean cancellations |
| Pretrained LLM Eval, LoRA SFT/GRPO & Bias | **`Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0)**: **70.0% Pass@1** (100% RAI, 40% reasoning), SFT loss `5.19 → 4.03` (verified LoRA weight update, held-out reward `0.6833 → 0.6874`), **1.00 counterfactual invariance**, **0.0 disparity** |
| Controlled Productivity Benchmark | **1.75x speedup** (3,223 ms sequential → 1,842 ms 4-worker parallel across 16 tasks / 36 test cases) |
| React TypeScript Dashboard | `tsc && vite build` passed, `vitest run` passed |

---

## Testing & Verification

```bash
# Python lint, static type check, and full test suite with coverage
ruff check evalforge apps training tests scripts
mypy evalforge apps
pytest --cov=evalforge --cov=apps --cov-report=term-missing

# Frontend typecheck, production build, and unit tests
cd apps/dashboard && npm run build && npm test

# Java JUnit runner (requires JDK 21 + Maven)
cd java-runner && mvn test
```

---

## Documentation & Audit Reports

- [Architecture Decision Records (ADRs)](docs/decisions/ADRS.md)
- [Evaluation, RLVR & Contamination Methodology](docs/methodology/METHODOLOGY.md)
- [Security Threat Model](docs/security/THREAT_MODEL.md)
- [Implementation Status](docs/reports/IMPLEMENTATION_STATUS.md)
- [Test Results](docs/reports/TEST_RESULTS.md)
- [Benchmark Results](docs/reports/BENCHMARK_RESULTS.md)
- [Security Validation](docs/reports/SECURITY_VALIDATION.md)
- [Deployment Readiness](docs/reports/DEPLOYMENT_READINESS.md)
- [Final Engineering Audit](docs/reports/FINAL_ENGINEERING_AUDIT.md)
- [Portfolio Engineering Evidence](docs/reports/RESUME_EVIDENCE.md)

---

## Known Limitations

- **Local CPU-Only Verification**: Real PyTorch + PEFT LoRA SFT and DPO post-training was executed on CPU using `sshleifer/tiny-gpt2` ([benchmarks/post_training_results.json](benchmarks/post_training_results.json)) to verify the training pipeline end-to-end; frontier-scale GPU training and external paid LLM API runs were not executed locally, and deterministic adapter runs are explicitly tagged `execution_mode: "deterministic_dev"`.
- **Environment Binaries**: Docker Engine, JDK/Maven, Helm, and Terraform were not installed on the local verification host; their manifests and tests are implemented and wired into `.github/workflows/ci.yml`.
- **Contamination Scope**: Contamination detection scans registered datasets and reference benchmarks; it cannot verify absence of overlap in closed third-party pretraining corpora.

## License

Licensed under the [Apache License 2.0](LICENSE).
