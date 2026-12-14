# Security Validation Report

All security tests live in `tests/security/test_security_boundaries.py` and `tests/integration/test_api_and_distributed.py`.

## Verified Controls

1. **Isolated Subprocess Execution (`evalforge/sandbox/runner.py`)**:
   - Verified blocking of `os`, `subprocess`, `open()`, and `__subclasses__()` dunder escape payloads via static AST scan before execution.
   - Verified hard subprocess timeout enforcement against infinite-loop payloads (`test_sandbox_enforces_timeout`).
   - Verified host environment stripping (no API keys or secrets passed to child process).
2. **Read-Only SQL Fixtures (`evalforge/environments/envs.py`)**:
   - Verified rejection of `DROP TABLE` / mutating SQL statements before execution + `PRAGMA query_only = ON`.
3. **API Authentication & RBAC (`apps/api/auth.py`)**:
   - Verified PBKDF2-HMAC-SHA256 salted password verification against server-side `UserRecord` (rejecting invalid credentials with `401` and never accepting client-supplied roles on token issuance).
   - Verified `403 Forbidden` enforcement when `viewer` role attempts privileged mutations (`POST /api/v1/models`) or audit access (`GET /api/v1/audit/events`).
4. **Hardened Sandbox, Parent-Side Answer Isolation & Safe Math Parser**:
   - Verified expected answers never enter the untrusted Python child process (`evalforge/sandbox/runner.py`).
   - Verified fail-closed `DockerContainerSandbox` behavior when strict container isolation is unavailable (`evalforge/sandbox/docker_runner.py`).
   - Verified constrained AST math parser blocks `__import__` and excessive exponents (`evalforge/sandbox/math_parser.py`).
4. **MCP Tool Least-Privilege Enforcement (`evalforge/mcp/server.py`)**:
   - Verified role allowlist rejection (`permission_denied`) and strict Pydantic schema validation (`invalid_arguments`).
5. **Responsible AI Controls (`evalforge/responsible_ai/controls.py`)**:
   - Verified email & SSN PII redaction and prompt-injection pattern detection.
6. **Secret Hygiene**:
   - Zero hardcoded API keys, credentials, or `.env` files committed in repository.
