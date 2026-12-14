"""P0/P1 regression tests: auth hardening, fail-closed Docker, math parser, RLVR GRPO, calibration, bias, async worker."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from apps.api.auth import hash_password, verify_password
from apps.api.main import app
from apps.worker.main import PersistentEvaluationWorker
from evalforge.capability_analysis.stats import pass_at_k, preference_accuracy, wilson_ci
from evalforge.datasets.registry import DatasetRegistry
from evalforge.evaluation.harness import EvaluationHarness
from evalforge.graders.calibration import run_grader_calibration
from evalforge.model_adapters.adapters import DeterministicDevAdapter
from evalforge.persistence.database import get_session_factory, init_db
from evalforge.persistence.models import UserRecord
from evalforge.persistence.object_store import ObjectStore
from evalforge.responsible_ai.bias import run_bias_mitigation_comparison
from evalforge.sandbox.docker_runner import DockerContainerSandbox
from evalforge.sandbox.math_parser import safe_parse_math_value
from evalforge.synthetic_data.generator import SyntheticTaskGenerator
from evalforge.training_signals.pipeline import TrainingSignalPipeline
from training.grpo.train_grpo import build_rlvr_reward_fn


def test_password_hashing_and_verification() -> None:
    hashed = hash_password("StrongPass!2026")
    assert verify_password("StrongPass!2026", hashed) is True
    assert verify_password("WrongPass!2026", hashed) is False


def test_constrained_math_parser_blocks_code_execution() -> None:
    assert safe_parse_math_value("(3 + 5) * 2") == 16.0
    assert safe_parse_math_value("sqrt(16) + 2^3") == 12.0
    with pytest.raises(ValueError):
        safe_parse_math_value("__import__('os').system('echo pwn')")
    with pytest.raises(ValueError):
        safe_parse_math_value("2 ** 1000000")


def test_docker_sandbox_fails_closed_when_unavailable() -> None:
    if not DockerContainerSandbox.is_available():
        sbx = DockerContainerSandbox()
        res = sbx.execute_test_cases("def solve(x):\n    return x\n", [{"input": [1], "expected": 1}])
        assert res.passed is False
        assert res.security_violation == "isolation_unavailable_fail_closed"


def test_immutable_object_store_blocks_overwrite(tmp_path) -> None:
    store = ObjectStore(tmp_path)
    store.put_bytes("ds", "manifest.json", b'{"v": 1}')
    # Same content is idempotent
    store.put_bytes("ds", "manifest.json", b'{"v": 1}')
    # Different content raises FileExistsError
    with pytest.raises(FileExistsError):
        store.put_bytes("ds", "manifest.json", b'{"v": 2}')


def test_grpo_rlvr_reward_function_uses_real_verifiers() -> None:
    tasks = SyntheticTaskGenerator(seed=42).generate_dataset(count=2, domains=["python_algorithms"])
    lookup = {t.task_id: t for t in tasks}
    reward_fn = build_rlvr_reward_fn(lookup)
    scores = reward_fn(
        completions=[tasks[0].reference_solution, "def solve(x):\n    return -999999\n"],
        task_id=[tasks[0].task_id, tasks[1].task_id],
    )
    assert scores[0] >= 0.85
    assert scores[1] <= 0.45
    # Unknown task fails closed with 0.0
    assert reward_fn(completions=["anything"], task_id=["unknown-task"]) == [0.0]


def test_training_signals_strictly_permit_only_validated_train_split(tmp_path) -> None:
    from evalforge.synthetic_data.schemas import ValidationStatus

    tasks = SyntheticTaskGenerator(seed=11).generate_dataset(count=12)
    # Construct explicit records across every status and split to prove strict filtering
    labeled = [
        tasks[0].model_copy(update={"validation_status": ValidationStatus.VALIDATED, "split": "train"}),
        tasks[1].model_copy(update={"validation_status": ValidationStatus.VALIDATED, "split": "train"}),
        tasks[2].model_copy(update={"validation_status": ValidationStatus.PENDING, "split": "train"}),
        tasks[3].model_copy(update={"validation_status": ValidationStatus.REJECTED, "split": "train"}),
        tasks[4].model_copy(update={"validation_status": ValidationStatus.QUARANTINED, "split": "train"}),
        tasks[5].model_copy(update={"validation_status": ValidationStatus.VALIDATED, "split": "unassigned"}),
        tasks[6].model_copy(update={"validation_status": ValidationStatus.VALIDATED, "split": "val"}),
        tasks[7].model_copy(update={"validation_status": ValidationStatus.VALIDATED, "split": "eval"}),
    ]
    adapter = DeterministicDevAdapter()
    harness = EvaluationHarness()
    outcomes = [harness.evaluate_task(t, adapter) for t in labeled]
    bundle = TrainingSignalPipeline(ObjectStore(tmp_path)).build_and_export("job-strict-train", outcomes)
    assert bundle.sft_count == 2
    assert bundle.grpo_count == 2
    summary = bundle.validation_summary
    assert summary["strict_train_only_enforced"] is True
    assert summary["excluded_by_status"]["pending"] == 1
    assert summary["excluded_by_status"]["rejected"] == 1
    assert summary["excluded_by_status"]["quarantined"] == 1
    assert summary["excluded_by_split"]["unassigned"] == 1
    assert summary["excluded_by_split"]["val"] == 1
    assert summary["excluded_by_split"]["eval"] == 1


def test_group_aware_splits_isolate_template_families(tmp_path) -> None:
    tasks = SyntheticTaskGenerator(seed=22).generate_dataset(count=40)
    reg = DatasetRegistry(ObjectStore(tmp_path))
    split_tasks = reg.assign_splits(tasks, group_aware=True)
    family_splits: dict[str, set[str]] = {}
    for t in split_tasks:
        fam = f"{t.capability}:{t.subcategory}:{t.provenance.template_id}"
        family_splits.setdefault(fam, set()).add(t.split)
    assert all(len(splits) == 1 for splits in family_splits.values())


def test_grader_calibration_and_statistical_utilities() -> None:
    cal = run_grader_calibration()
    assert cal["all_calibrated"] is True
    assert cal["determinism_agreement"] == 1.0

    assert pass_at_k(10, 5, 1) == 0.5
    assert pass_at_k(10, 10, 5) == 1.0
    lo, hi = wilson_ci(80, 100)
    assert 0.70 < lo < 0.80 < hi < 0.88
    assert preference_accuracy([0.9, 0.8, 0.4], [0.2, 0.3, 0.5]) == round(2 / 3, 4)


def test_counterfactual_bias_mitigation_reduces_disparity() -> None:
    res = run_bias_mitigation_comparison()
    assert res["pre_mitigation"]["bias_gate_passed"] is False
    assert res["post_mitigation"]["bias_gate_passed"] is True
    assert res["post_mitigation"]["demographic_parity_gap"] == 0.0
    assert res["disparity_reduction"] > 0.0


@pytest.mark.asyncio
async def test_async_worker_queue_cancel_and_human_review() -> None:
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
        # Bad password rejected
        bad = await client.post(
            "/api/v1/auth/token",
            json={"username": "evalforge-admin", "password": "WrongPassword!"},
        )
        assert bad.status_code == 401

        admin_tok = (
            await client.post(
                "/api/v1/auth/token",
                json={"username": "evalforge-admin", "password": "EvalForgeAdmin!2026"},
            )
        ).json()["access_token"]
        viewer_tok = (
            await client.post(
                "/api/v1/auth/token",
                json={"username": "evalforge-viewer", "password": "EvalForgeViewer!2026"},
            )
        ).json()["access_token"]

        admin_h = {"Authorization": f"Bearer {admin_tok}"}
        viewer_h = {"Authorization": f"Bearer {viewer_tok}"}

        # Audit events blocked for viewer, allowed for admin
        assert (await client.get("/api/v1/audit/events", headers=viewer_h)).status_code == 403
        assert (await client.get("/api/v1/audit/events", headers=admin_h)).status_code == 200

        # Calibration & bias endpoints
        assert (await client.get("/api/v1/graders/calibration")).json()["all_calibrated"] is True
        assert (await client.get("/api/v1/responsible-ai/bias")).json()["post_mitigation"]["bias_gate_passed"] is True

        import uuid

        u = uuid.uuid4().hex[:6]
        m = (
            await client.post(
                "/api/v1/models",
                headers=admin_h,
                json={"name": f"wk-m-{u}", "provider": "deterministic_dev", "model_identifier": f"wk-{u}"},
            )
        ).json()
        ds = (
            await client.post(
                "/api/v1/datasets/generate",
                headers=admin_h,
                json={"name": f"wk-ds-{u}", "version": "v1", "count": 10, "seed": 5, "seed_contamination_examples": True},
            )
        ).json()

        # Enqueue async job and execute with PersistentEvaluationWorker
        queued = (
            await client.post(
                "/api/v1/evaluations/jobs",
                headers=admin_h,
                json={"model_id": m["id"], "dataset_id": ds["dataset_id"], "async_mode": True},
            )
        ).json()
        assert queued["status"] == "QUEUED"

        worker = PersistentEvaluationWorker(worker_id=f"test-worker-{u}")
        res = await worker.poll_once()
        assert res is not None
        assert res["status"] == "COMPLETED"

        # Enqueue second async job and cancel before execution
        q2 = (
            await client.post(
                "/api/v1/evaluations/jobs",
                headers=admin_h,
                json={"model_id": m["id"], "dataset_id": ds["dataset_id"], "async_mode": True},
            )
        ).json()
        cancelled = (
            await client.post(f"/api/v1/evaluations/jobs/{q2['id']}/cancel", headers=admin_h)
        ).json()
        assert cancelled["status"] == "CANCELLED"

        # Human review of contamination finding
        findings = (await client.get(f"/api/v1/contamination/findings?dataset_id={ds['dataset_id']}")).json()
        if findings:
            reviewed = (
                await client.patch(
                    f"/api/v1/contamination/findings/{findings[0]['id']}/review",
                    headers=admin_h,
                    json={"review_status": "confirmed_contaminated", "reviewer_note": "Verified duplicate"},
                )
            ).json()
            assert reviewed["review_status"] == "confirmed_contaminated"
