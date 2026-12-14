# Deployment Readiness Report

## Verification Classification

| Deployment Target | Status | Notes |
|---|---|---|
| Local Python Control Plane + Worker + SQLite + Object Store | **LOCALLY EXECUTED AND VERIFIED** | Verified via `pytest`, `scripts/run_demo.py`, `scripts/run_benchmarks.py` |
| React + TypeScript Dashboard (Vite Production Bundle) | **LOCALLY EXECUTED AND VERIFIED** | `tsc && vite build` + `vitest run` passed |
| Docker Compose (`core` and `extended` profiles) | **IMPLEMENTED BUT NOT EXECUTED** | `docker-compose.yml`, `Dockerfile.api`, `Dockerfile.dashboard` complete; Docker Engine not installed on local host |
| Kubernetes Manifests & Helm Chart (`infrastructure/kubernetes/`, `infrastructure/helm/`) | **IMPLEMENTED BUT NOT EXECUTED** | Includes RBAC, HPA, PDB, NetworkPolicy (egress deny), optional gVisor `runtimeClassName`; `helm lint` configured in GitHub Actions CI |
| Terraform AWS EKS Reference (`infrastructure/terraform/`) | **IMPLEMENTED BUT NOT EXECUTED** | Encrypted, versioned S3 artifacts + IAM worker role templates; live cloud deployment not performed |

## Hardware Requirements
- **Lightweight Local Dev Profile**: 4+ CPU cores, 8 GB RAM, 2 GB disk (no GPU required).
- **Extended Distributed Profile (Docker Compose + Postgres/Redis/MinIO/MLflow/Prometheus/Grafana)**: 8+ CPU cores, 16 GB RAM, 10 GB disk.
- **Live Post-Training Profile (SFT/DPO/GRPO on 0.5B–3B models)**: NVIDIA GPU with >= 16 GB VRAM (optional; dry-run validation runs on CPU).
