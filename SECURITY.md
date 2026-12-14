# Security Policy

## Trust Boundaries

Frontier EvalForge enforces a strict separation between:
1. **Trusted Control & Reward Plane**: FastAPI API, JWT/RBAC enforcement, dataset registry, automated graders, and verifiable reward computation.
2. **Untrusted Execution Boundary**: Model-generated Python, Java, SQL, and tool invocations execute inside isolated subprocess sandboxes (`evalforge/sandbox/runner.py`) with static AST import/builtin blocking, stripped environment variables (no host secrets), read-only SQLite fixtures (`PRAGMA query_only = ON`), strict execution timeouts, and output byte caps.
3. **Kubernetes Hardening**: Non-root container images, default-deny egress `NetworkPolicy` for worker pods, and optional `gVisor` `RuntimeClass` integration.

## Secret Handling

- Never commit `.env` files, API keys, or private credentials.
- External model provider keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `HUGGINGFACE_TOKEN`) are optional and never passed into sandboxed child processes.

## Reporting Vulnerabilities

Open a private security advisory or contact the repository maintainers with reproduction steps and affected component versions.
