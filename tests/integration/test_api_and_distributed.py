"""Integration, distributed failure recovery, and FastAPI end-to-end tests."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from apps.api.main import app
from evalforge.agents.workflow import build_evalforge_graph
from evalforge.distributed.executor import DistributedEvaluator
from evalforge.model_adapters.adapters import DeterministicDevAdapter
from evalforge.persistence.database import init_db
from evalforge.synthetic_data.generator import SyntheticTaskGenerator
from training.dpo.train_dpo import run_dpo
from training.grpo.train_grpo import run_grpo
from training.sft.train_sft import run_sft


@pytest.mark.asyncio
async def test_distributed_worker_recovers_from_transient_failure() -> None:
    tasks = SyntheticTaskGenerator(seed=15).generate_dataset(count=12)
    adapter = DeterministicDevAdapter(model_identifier="recovery-test-v1")
    evaluator = DistributedEvaluator(num_workers=3, max_retries=2)
    res = await evaluator.run_batch(
        tasks,
        adapter,
        simulated_transient_failures={tasks[0].task_id, tasks[5].task_id},
    )
    assert len(res.outcomes) == 12
    assert len(res.failed_task_ids) == 0
    assert res.retries_performed == 2


def test_langgraph_agentic_workflow_executes_full_loop() -> None:
    graph = build_evalforge_graph()
    out = graph.invoke({"seed": 33, "task_count": 14, "max_action_budget": 10})
    stages = [t["stage"] for t in out["trace"]]
    assert "task_generation" in stages
    assert "reference_validation" in stages
    assert "contamination_and_taxonomy" in stages
    assert "evaluation_and_gap_analysis" in stages


@pytest.mark.asyncio
async def test_api_end_to_end_lifecycle_and_idempotency(tmp_path) -> None:
    from sqlalchemy import select

    from apps.api.auth import hash_password
    from evalforge.persistence.database import get_session_factory
    from evalforge.persistence.models import UserRecord

    await init_db()
    async with get_session_factory()() as session:
        for uname, email, role, pwd in [
            ("evalforge-admin", "admin@evalforge.local", "admin", "EvalForgeAdmin!2026"),
            ("evalforge-viewer", "viewer@evalforge.local", "viewer", "EvalForgeViewer!2026"),
        ]:
            if (
                await session.execute(select(UserRecord).where(UserRecord.username == uname))
            ).scalar_one_or_none() is None:
                session.add(
                    UserRecord(username=uname, email=email, role=role, password_hash=hash_password(pwd))
                )
        await session.commit()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/healthz")).status_code == 200
        assert (await client.get("/readyz")).status_code == 200
        assert (await client.get("/metrics")).status_code == 200

        tok_res = await client.post(
            "/api/v1/auth/token",
            json={"username": "evalforge-admin", "password": "EvalForgeAdmin!2026"},
        )
        assert tok_res.status_code == 200
        headers = {"Authorization": f"Bearer {tok_res.json()['access_token']}"}

        viewer_tok = (
            await client.post(
                "/api/v1/auth/token",
                json={"username": "evalforge-viewer", "password": "EvalForgeViewer!2026"},
            )
        ).json()["access_token"]
        forbidden = await client.post(
            "/api/v1/models",
            headers={"Authorization": f"Bearer {viewer_tok}"},
            json={
                "name": "should-fail",
                "provider": "deterministic_dev",
                "model_identifier": "x",
            },
        )
        assert forbidden.status_code == 403

        # Register model
        import uuid

        unique = uuid.uuid4().hex[:6]
        m = (
            await client.post(
                "/api/v1/models",
                headers=headers,
                json={
                    "name": f"api-test-model-{unique}",
                    "provider": "deterministic_dev",
                    "model_identifier": f"det-{unique}",
                },
            )
        ).json()

        # Generate dataset
        ds = (
            await client.post(
                "/api/v1/datasets/generate",
                headers=headers,
                json={
                    "name": f"api-ds-{unique}",
                    "version": "v1",
                    "count": 15,
                    "seed": 19,
                    "seed_contamination_examples": True,
                },
            )
        ).json()
        assert ds["contamination"]["quarantined_count"] >= 2

        # Submit evaluation job + verify idempotent replay
        idem = f"idem-{unique}"
        j1 = (
            await client.post(
                "/api/v1/evaluations/jobs",
                headers=headers,
                json={
                    "model_id": m["id"],
                    "dataset_id": ds["dataset_id"],
                    "split": "all",
                    "idempotency_key": idem,
                },
            )
        ).json()
        j2 = (
            await client.post(
                "/api/v1/evaluations/jobs",
                headers=headers,
                json={
                    "model_id": m["id"],
                    "dataset_id": ds["dataset_id"],
                    "split": "all",
                    "idempotency_key": idem,
                },
            )
        ).json()
        assert j1["id"] == j2["id"]
        assert j2["idempotent_replay"] is True

        # Check overview, results, trajectories, signals, audit
        assert (await client.get("/api/v1/overview")).status_code == 200
        assert len((await client.get(f"/api/v1/evaluations/jobs/{j1['id']}/results")).json()) > 0
        assert len((await client.get(f"/api/v1/evaluations/jobs/{j1['id']}/trajectories")).json()) > 0
        assert len((await client.get("/api/v1/audit/events")).json()) > 0

        # Validate SFT / DPO / GRPO dry-run scripts on exported training signals
        signals = (await client.get("/api/v1/training/signals")).json()
        from pathlib import Path

        from evalforge.persistence.object_store import ObjectStore

        store = ObjectStore()
        repo_root = Path(__file__).resolve().parents[2]
        cfg = tmp_path / "lora.yaml"
        cfg.write_text(
            (repo_root / "training" / "configs" / "lora_default.yaml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        for sig in signals:
            if sig["job_id"] == j1["id"]:
                p = store.resolve_uri(sig["artifact_uri"])
                if sig["signal_type"] == "sft" and sig["record_count"] > 0:
                    assert run_sft(p, cfg, tmp_path / "sft", dry_run=True)["mode"] == "dry_run_validated"
                elif sig["signal_type"] == "dpo" and sig["record_count"] > 0:
                    assert run_dpo(p, cfg, tmp_path / "dpo", dry_run=True)["mode"] == "dry_run_validated"
                elif sig["signal_type"] == "grpo" and sig["record_count"] > 0:
                    assert run_grpo(p, cfg, tmp_path / "grpo", dry_run=True)["mode"] == "dry_run_validated"
