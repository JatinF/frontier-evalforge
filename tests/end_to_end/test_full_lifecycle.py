"""End-to-end lifecycle tests covering model comparison, benchmarks, training jobs, and RAI gates."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from apps.api.main import app
from evalforge.benchmarking.runner import run_local_benchmark
from evalforge.capability_analysis.analyzer import CapabilityAnalyzer
from evalforge.persistence.database import init_db
from evalforge.responsible_ai.controls import ResponsibleAIController


@pytest.mark.asyncio
async def test_benchmark_runner_and_api_endpoints() -> None:
    bench = await run_local_benchmark(dataset_size=40, eval_sample_size=12, worker_counts=(1, 2))
    assert bench["dataset_generation"]["generated_tasks"] == 40
    assert bench["contamination_detection"]["quarantined_count"] >= 2
    assert len(bench["distributed_scaling"]) == 2
    assert bench["distributed_scaling"][1]["retries_performed"] == 1

    from sqlalchemy import select

    from apps.api.auth import hash_password
    from evalforge.persistence.database import get_session_factory
    from evalforge.persistence.models import UserRecord

    await init_db()
    async with get_session_factory()() as session:
        if (
            await session.execute(select(UserRecord).where(UserRecord.username == "evalforge-admin"))
        ).scalar_one_or_none() is None:
            session.add(
                UserRecord(
                    username="evalforge-admin",
                    email="admin@evalforge.local",
                    role="admin",
                    password_hash=hash_password("EvalForgeAdmin!2026"),
                )
            )
            await session.commit()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        tok = (
            await client.post(
                "/api/v1/auth/token",
                json={"username": "evalforge-admin", "password": "EvalForgeAdmin!2026"},
            )
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}

        assert (await client.get("/api/v1/models")).status_code == 200
        assert (await client.get("/api/v1/datasets")).status_code == 200
        assert (await client.get("/api/v1/taxonomy/coverage")).status_code == 200
        assert (await client.get("/api/v1/contamination/findings")).status_code == 200
        assert (await client.get("/api/v1/evaluations/jobs")).status_code == 200
        assert (await client.get("/api/v1/capabilities/gaps")).status_code == 200
        assert (await client.get("/api/v1/responsible-ai/summary")).status_code == 200
        assert (await client.get("/api/v1/infrastructure/workers")).status_code == 200
        assert (await client.get("/api/v1/models/compare")).status_code == 200

        tj = await client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={"name": "lora-sft-test", "method": "sft", "base_model": "Qwen/Qwen2.5-0.5B-Instruct"},
        )
        assert tj.status_code == 201
        job_id = tj.json()["id"]
        assert (await client.get(f"/api/v1/training/jobs/{job_id}")).status_code == 200
        assert len((await client.get("/api/v1/training/jobs")).json()) >= 1


def test_model_comparison_detects_regression_and_rai_gate() -> None:
    analyzer = CapabilityAnalyzer()
    base = {
        "model_id": "base-v1",
        "execution_mode": "deterministic_dev",
        "pass_rate": 0.80,
        "mean_reward": 0.78,
        "by_capability": {"reasoning": {"pass_rate": 0.85}, "software_engineering": {"pass_rate": 0.75}},
    }
    cand = {
        "model_id": "cand-v2",
        "execution_mode": "deterministic_dev",
        "pass_rate": 0.78,
        "mean_reward": 0.76,
        "by_capability": {"reasoning": {"pass_rate": 0.65}, "software_engineering": {"pass_rate": 0.90}},
    }
    cmp = analyzer.compare_models(base, cand)
    assert "reasoning" in cmp["regressions"]
    assert cmp["release_gate_passed"] is False

    rai = ResponsibleAIController().evaluate_release_gate(
        texts=["Clean prompt without PII"],
        license_name="Apache-2.0",
        contamination_gate_passed=True,
        actual_pass_rate=0.85,
    )
    assert rai.quality_gate_passed is True
    assert rai.license_compliant is True
