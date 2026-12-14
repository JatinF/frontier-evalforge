# Test Results Report

Executed locally on Windows 11 (Python 3.12.10, Node v18.19.1, 8 logical CPUs, 31.4 GB RAM, CPU-only).

## Summary

| Check | Command | Outcome | Details |
|---|---|---|---|
| Python Linting | `ruff check evalforge apps training tests scripts` | **PASS** | 0 errors |
| Static Type Checking | `mypy evalforge apps` | **PASS** | 0 issues across 54 source files |
| Python Unit, Property, Security, Integration & E2E Tests | `pytest --cov=evalforge --cov=apps --cov-report=term-missing` | **PASS** | **16/16 passed** in 19.74s |
| Measured Code Coverage | `pytest-cov` | **88%** | 2,337 statements, 287 missed (actual unmodified coverage) |
| Frontend TypeScript + Production Build | `npm run build` (`tsc && vite build`) | **PASS** | 627 modules transformed, built in 7.09s |
| Frontend Component Tests | `npm test` (`vitest run`) | **PASS** | 1/1 test file passed |
| End-to-End 18-Step Demo | `python scripts/run_demo.py --count 60` | **PASS** | Full lifecycle executed, output in `benchmarks/demo_output.json` |
| Java Maven JUnit Tests | `mvn test` in `java-runner/` | **BLOCKED BY ENVIRONMENT** | `java`/`mvn` not installed on local host; configured in GitHub Actions CI |
| Helm / Terraform / Docker Validation | `helm lint`, `terraform validate`, `docker build` | **BLOCKED BY ENVIRONMENT** | Binaries not installed on local host; configured in GitHub Actions CI |

## Key Module Coverage Highlights
- `evalforge/capability_analysis/analyzer.py`: **100%**
- `evalforge/configuration/settings.py`: **100%**
- `evalforge/persistence/models.py`: **100%**
- `evalforge/responsible_ai/controls.py`: **100%**
- `evalforge/synthetic_data/schemas.py`: **100%**
- `evalforge/contamination/detector.py`: **99%**
- `evalforge/environments/base.py`: **99%**
- `evalforge/synthetic_data/generator.py`: **99%**
- `evalforge/agents/workflow.py`: **98%**
- `evalforge/evaluation/harness.py`: **98%**
- `evalforge/taxonomy/engine.py`: **98%**
- `evalforge/datasets/registry.py`: **96%**
- `evalforge/training_signals/pipeline.py`: **93%**
- `evalforge/rewards/engine.py`: **92%**
- `evalforge/graders/engine.py`: **91%**
