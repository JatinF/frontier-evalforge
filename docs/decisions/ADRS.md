# Architecture Decision Records (ADRs)

## ADR-001: Modular Backend vs Independent Microservices
- **Context**: The platform spans 8 logical planes (control, orchestration, distributed execution, evaluation, data, training, governance, presentation).
- **Problem**: Prematurely splitting into 10+ microservices creates distributed transaction overhead, schema drift, and brittle local setup.
- **Options Considered**: (A) 10 independent microservices, (B) Modular Python control plane + separately scalable worker processes.
- **Decision**: Modular FastAPI control plane with cleanly isolated package boundaries (`evalforge/*`) and separately scalable workers (`apps/worker`).
- **Rationale**: Preserves transactional integrity for job/dataset state while allowing worker horizontal scaling independently.
- **Trade-offs**: Control plane shares a deployment unit; mitigated by horizontal pod autoscaling and stateless API design.
- **Consequences**: Single-command local startup and low operational overhead without sacrificing logical separation.

## ADR-002: Ray vs Bounded Local Multi-Worker Execution
- **Context**: Evaluation suites require parallel execution across multiple isolated sandboxes with retry and backpressure.
- **Problem**: Ray provides cluster-scale actor scheduling, but requires heavy runtime setup for lightweight developer machines.
- **Options Considered**: (A) Ray-only, (B) Celery/RabbitMQ, (C) Hybrid `DistributedEvaluator` supporting optional Ray backend and bounded local multi-worker pool.
- **Decision**: Hybrid `DistributedEvaluator` with asyncio semaphore backpressure, deterministic retry, and optional Ray activation (`EVALFORGE_ENABLE_RAY=true`).
- **Rationale**: Zero-friction local execution with measured 2.11x speedup on 4 workers, while preserving Ray cluster readiness.
- **Trade-offs**: Local pool is single-node; multi-node scale requires enabling Ray.
- **Consequences**: Reproducible local benchmarks and failure-recovery tests without external broker dependencies.

## ADR-003: PostgreSQL / SQLite Durable Job State
- **Context**: Evaluation jobs, dataset memberships, trajectories, and audit trails require relational integrity and idempotency.
- **Problem**: Storing job state solely in memory or Redis risks data loss and duplicate execution on worker restarts.
- **Options Considered**: (A) Redis-only, (B) Document DB, (C) SQLAlchemy 2.0 ORM targeting PostgreSQL in Docker/K8s and SQLite locally with Alembic migrations.
- **Decision**: Relational durable job state with unique `idempotency_key` constraints and foreign-key lineage.
- **Rationale**: Guarantees referential integrity across models, datasets, tasks, jobs, results, and training signals.
- **Trade-offs**: Large artifacts (Parquet/JSONL) must be offloaded to object storage.
- **Consequences**: Clean relational queries for dashboard views and auditable idempotent replays.

## ADR-004: Deterministic vs Model-Based Grading
- **Context**: Frontier RLVR requires reliable, tamper-resistant reward signals.
- **Problem**: LLM-as-a-judge graders introduce variance, cost, and reward-hacking vectors.
- **Options Considered**: (A) LLM-only grading, (B) Deterministic execution/symbolic/SQL/tool graders with optional rubric extension.
- **Decision**: Deterministic execution and symbolic verification as the primary grading tier.
- **Rationale**: 100% repeatable grading across runs; eliminates judge drift.
- **Trade-offs**: Open-ended prose tasks require rubric/LLM graders as secondary layers.
- **Consequences**: Verifiable rewards suitable for GRPO and DPO preference construction.

## ADR-005: Sandbox Isolation and Trust Boundaries
- **Context**: Evaluating model-generated code executes untrusted input.
- **Problem**: Direct `exec()` in the API process risks host compromise, secret exfiltration, and infinite loops.
- **Options Considered**: (A) In-process exec, (B) Subprocess sandbox with AST scan + stripped env + timeouts + optional K8s gVisor RuntimeClass.
- **Decision**: Multi-layer isolation: static AST scanner rejecting forbidden imports/dunders, isolated `-I` subprocess with stripped env and timeout, read-only SQLite fixtures, and K8s default-deny egress + gVisor profile.
- **Rationale**: Prevents host secret leakage and resource exhaustion locally while providing kernel-level isolation in K8s.
- **Trade-offs**: Subprocess spawn adds ~120ms overhead per Python task.
- **Consequences**: Untrusted code never executes in the control plane process.

## ADR-006: Immutable Dataset Versioning & Split Disjointness
- **Context**: Reproducible benchmarking requires preventing silent dataset drift and train/eval leakage.
- **Decision**: Content-addressed manifests (SHA-256) with deterministic `content_hash`-bucketed `train`/`val`/`eval` partitions and automated disjointness verification.
- **Consequences**: Any bit-level artifact modification fails `ObjectStore.verify_integrity()`.

## ADR-007: Multi-Layer Contamination Detection
- **Context**: Synthetic generation and benchmark aggregation risk exact and near-duplicate leakage.
- **Decision**: 4-stage pipeline: normalized SHA-256 exact hash, 128-permutation MinHash LSH, TF-IDF cosine semantic similarity, and external reference benchmark cross-check with automatic quarantine.
- **Consequences**: Explicit quarantine audit trail; clearly scoped to available corpora (does not claim visibility into closed pretraining sets).

## ADR-008: Correctness-Dominated Reward Composition
- **Context**: Composite rewards that weight speed or formatting too heavily invite reward hacking.
- **Decision**: Mandatory correctness gate — failed solutions or constraint violations are strictly capped below 0.45 (or 0.0 on constraint violation), verified by Hypothesis property tests.
- **Consequences**: Fast wrong answers can never outscore slower correct solutions.

## ADR-009: Model Adapter Abstraction & Execution Mode Separation
- **Context**: Platform must run locally without paid credentials while supporting real external/local LLMs.
- **Decision**: Common `ModelAdapter` interface with explicit `execution_mode` (`deterministic_dev`, `local_model`, `external_api`) propagated into every job record and report.
- **Consequences**: Deterministic dev runs are never disguised as live LLM benchmarks.

## ADR-010: Small-Model PEFT/LoRA Post-Training & Local-First Deployment
- **Context**: Full-parameter frontier training is infeasible on developer workstations.
- **Decision**: Provide reproducible TRL + PEFT LoRA entrypoints for SFT, DPO, and GRPO with validated `--dry-run` mode on CPU-only hosts and full GPU execution configs when hardware permits.
- **Consequences**: Training signal schemas and trainer configs are verified in CI without requiring paid cloud GPUs.
