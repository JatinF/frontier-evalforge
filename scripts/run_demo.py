"""Reproducible end-to-end demonstration of Frontier EvalForge (zero external credentials required)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from httpx import ASGITransport, AsyncClient

from apps.api.main import app
from evalforge.agents.workflow import build_evalforge_graph
from evalforge.persistence.database import init_db
from evalforge.synthetic_data.generator import SyntheticTaskGenerator


async def run_end_to_end_demo(task_count: int = 60, output_path: Path | None = None) -> dict:
    """Execute the complete 18-step EvalForge lifecycle against the FastAPI Control Plane."""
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
    async with AsyncClient(transport=transport, base_url="http://evalforge.local") as client:
        # 1. Authenticate with server-side verified credentials
        tok = (
            await client.post(
                "/api/v1/auth/token",
                json={"username": "evalforge-admin", "password": "EvalForgeAdmin!2026"},
            )
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}

        # 2. Register baseline & candidate deterministic dev adapters
        suffix = f"{task_count}"
        base_resp = await client.post(
            "/api/v1/models",
            headers=headers,
            json={
                "name": f"baseline-det-{suffix}",
                "provider": "deterministic_dev",
                "model_identifier": "deterministic-baseline-v1",
                "parameters": {
                    "capability_accuracy": {
                        "software_engineering": 0.65,
                        "reasoning": 0.55,
                        "tool_usage": 0.70,
                        "agentic_workflows": 0.50,
                        "data_engineering": 0.60,
                        "responsible_ai": 0.80,
                    }
                },
            },
        )
        if base_resp.status_code == 201:
            base_model = base_resp.json()
        else:
            models = (await client.get("/api/v1/models")).json()
            base_model = next(m for m in models if m["name"] == f"baseline-det-{suffix}")

        cand_resp = await client.post(
            "/api/v1/models",
            headers=headers,
            json={
                "name": f"candidate-det-{suffix}",
                "provider": "deterministic_dev",
                "model_identifier": "deterministic-candidate-v2",
                "parameters": {
                    "capability_accuracy": {
                        "software_engineering": 0.88,
                        "reasoning": 0.82,
                        "tool_usage": 0.90,
                        "agentic_workflows": 0.80,
                        "data_engineering": 0.85,
                        "responsible_ai": 0.95,
                    }
                },
            },
        )
        if cand_resp.status_code == 201:
            cand_model = cand_resp.json()
        else:
            models = (await client.get("/api/v1/models")).json()
            cand_model = next(m for m in models if m["name"] == f"candidate-det-{suffix}")

        # 3-7. Generate synthetic dataset with seeded contamination, validate, scan, split, register
        import time

        version_tag = f"v1.0.{int(time.time())}"
        ds = (
            await client.post(
                "/api/v1/datasets/generate",
                headers=headers,
                json={
                    "name": "evalforge-demo",
                    "version": version_tag,
                    "count": task_count,
                    "seed": 42,
                    "seed_contamination_examples": True,
                },
            )
        ).json()

        # 8-14. Run distributed baseline & candidate evaluations
        base_job = (
            await client.post(
                "/api/v1/evaluations/jobs",
                headers=headers,
                json={
                    "model_id": base_model["id"],
                    "dataset_id": ds["dataset_id"],
                    "split": "all",
                    "num_workers": 4,
                },
            )
        ).json()

        cand_job = (
            await client.post(
                "/api/v1/evaluations/jobs",
                headers=headers,
                json={
                    "model_id": cand_model["id"],
                    "dataset_id": ds["dataset_id"],
                    "split": "all",
                    "num_workers": 4,
                },
            )
        ).json()

        # 15-17. Compare models, inspect gaps, taxonomy coverage, and Responsible AI gate
        comparison = (
            await client.get(
                f"/api/v1/models/compare?baseline_job_id={base_job['id']}&candidate_job_id={cand_job['id']}"
            )
        ).json()
        gaps = (await client.get("/api/v1/capabilities/gaps")).json()
        coverage = (await client.get(f"/api/v1/taxonomy/coverage?dataset_id={ds['dataset_id']}")).json()
        rai = (await client.get("/api/v1/responsible-ai/summary")).json()

        # 18. Generate targeted follow-up tasks from identified gaps + run LangGraph workflow
        targeted = SyntheticTaskGenerator(seed=999).generate_targeted_tasks(gaps[:3], tasks_per_gap=3)
        graph = build_evalforge_graph()
        graph_state = graph.invoke({"seed": 77, "task_count": 16, "max_action_budget": 8})

        report = {
            "execution_mode": "deterministic_dev_end_to_end_demo",
            "dataset": ds,
            "taxonomy_coverage": {
                "total_subcategories": coverage["total_subcategories"],
                "covered_subcategories": coverage["covered_subcategories"],
                "coverage_ratio": coverage["subcategory_coverage_ratio"],
            },
            "baseline_evaluation": {
                "job_id": base_job["id"],
                "pass_rate": base_job["pass_rate"],
                "mean_reward": base_job["mean_reward"],
                "training_signals": base_job["training_signals"],
            },
            "candidate_evaluation": {
                "job_id": cand_job["id"],
                "pass_rate": cand_job["pass_rate"],
                "mean_reward": cand_job["mean_reward"],
            },
            "model_comparison": comparison,
            "capability_gaps_found": len(gaps),
            "targeted_followup_tasks_generated": len(targeted),
            "langgraph_trace": graph_state.get("trace", []),
            "responsible_ai_gate": rai,
        }
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Frontier EvalForge E2E Demo")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/demo_output.json"))
    args = parser.parse_args()
    res = asyncio.run(run_end_to_end_demo(task_count=args.count, output_path=args.output))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
