# Threat Model — Frontier EvalForge

## Assets Protected
1. Control-plane host filesystem, environment variables, and external model API credentials.
2. Reward computation integrity (preventing candidate code from tampering with grades or rewards).
3. Durable database integrity (preventing SQL injection or destructive queries in SQL evaluation fixtures).
4. Tool execution boundaries (preventing unauthorized MCP tool invocation).

## Threat Matrix & Mitigations

| Threat | Vector | Implemented Mitigation | Verification |
|---|---|---|---|
| Arbitrary host code execution | Model outputs `os.system` / `subprocess` / `open` | Static AST blocker + isolated `python -I` subprocess with restricted builtins (`evalforge/sandbox/runner.py`) | `tests/security/test_security_boundaries.py` |
| Secret exfiltration | Model reads `os.environ` | Host environment stripped to minimal `PATH`/`SYSTEMROOT` before subprocess spawn | `evalforge/sandbox/runner.py` |
| Resource exhaustion (DoS) | Infinite loop in candidate code | Subprocess hard `timeout` (`subprocess.TimeoutExpired`) + output byte cap (`64 KiB`) | `test_sandbox_enforces_timeout` |
| SQL fixture tampering | `DROP TABLE` / `INSERT` in candidate SQL | Regex write/DDL guard + `PRAGMA query_only = ON` on ephemeral `:memory:` DB | `test_sql_environment_blocks_mutating_statements` |
| Unauthorized API mutation | Viewer invokes job/model creation | FastAPI JWT + RBAC `require_roles("engineer", "admin")` (`apps/api/auth.py`) | `test_api_end_to_end_lifecycle_and_idempotency` |
| Unauthorized MCP tool call | Untrusted role calls privileged tool | `EvalForgeMCPServer` role allowlist + Pydantic schema validation | `test_mcp_server_permission_and_validation` |
| Container escape (K8s) | Compromised worker pod | Non-root container, `seccompProfile: RuntimeDefault`, default-deny egress `NetworkPolicy`, optional `gVisor` RuntimeClass | `infrastructure/kubernetes/manifests.yaml` |
