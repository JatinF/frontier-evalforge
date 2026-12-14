# Contributing to Frontier EvalForge

## Development Workflow

1. Bootstrap local environment: `make bootstrap`
2. Run linting & type checks: `make lint && make typecheck`
3. Run tests with coverage: `make test`
4. Run reproducible demo: `make demo`

## Engineering Standards

- No fabricated metrics, hardcoded dashboard values, or silent mock substitutions.
- All new evaluation environments must implement `VerifiableTaskEnv` and include unit + security tests.
- Maintain strict separation between untrusted execution and trusted reward computation.
