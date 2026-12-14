"""Unit and property-based tests for synthetic data, taxonomy, environments, graders, and rewards."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from evalforge.contamination.detector import ContaminationDetector
from evalforge.datasets.registry import DatasetRegistry
from evalforge.environments.envs import create_environment
from evalforge.graders.engine import GradeResult
from evalforge.mcp.server import EvalForgeMCPServer
from evalforge.rewards.engine import VerifiableRewardEngine
from evalforge.synthetic_data.generator import SyntheticTaskGenerator
from evalforge.synthetic_data.schemas import RewardConfig, ValidationStatus
from evalforge.synthetic_data.validator import ReferenceSolutionValidator
from evalforge.taxonomy.engine import TaxonomyEngine


def test_synthetic_generation_and_reference_validation() -> None:
    gen = SyntheticTaskGenerator(seed=42, dataset_version="v1.0.0-test")
    tasks = gen.generate_dataset(count=44)
    assert len(tasks) == 44
    validated, report = ReferenceSolutionValidator().validate_batch(tasks)
    assert report.validated == 44
    assert report.rejected == 0
    assert all(t.validation_status == ValidationStatus.VALIDATED for t in validated)


def test_taxonomy_covers_20_plus_subcategories_and_4_difficulties() -> None:
    gen = SyntheticTaskGenerator(seed=123)
    tasks = gen.generate_dataset(count=220)
    cov = TaxonomyEngine().compute_coverage(tasks)
    assert cov["total_subcategories"] >= 28
    assert cov["covered_subcategories"] >= 20
    assert all(v > 0 for v in cov["by_difficulty"].values())


def test_contamination_detector_catches_seeded_exact_and_near_duplicates() -> None:
    gen = SyntheticTaskGenerator(seed=55)
    tasks = gen.generate_dataset(count=20)
    exact_dup = tasks[0].model_copy(update={"task_id": "dup-exact"})
    near_dup = tasks[1].model_copy(
        update={
            "task_id": "dup-near",
            "instruction": tasks[1].instruction + " Ensure deterministic output.",
        }
    )
    scanned, report = ContaminationDetector().scan(
        tasks + [exact_dup, near_dup],
        reference_benchmarks=[{"id": "ref-bm-1", "text": tasks[2].instruction}],
    )
    assert report.exact_duplicates >= 1
    assert (report.near_duplicates + report.semantic_matches) >= 1
    assert report.benchmark_overlaps >= 1
    assert report.quarantined_count >= 3
    quarantined = [t for t in scanned if t.validation_status == ValidationStatus.QUARANTINED]
    assert len(quarantined) == report.quarantined_count


def test_dataset_splits_are_disjoint_and_reproducible(tmp_path) -> None:
    gen = SyntheticTaskGenerator(seed=7)
    tasks = gen.generate_dataset(count=50)
    from evalforge.persistence.object_store import ObjectStore

    reg = DatasetRegistry(object_store=ObjectStore(tmp_path))
    split_a = reg.assign_splits(tasks)
    split_b = reg.assign_splits(tasks)
    assert [t.split for t in split_a] == [t.split for t in split_b]
    check = reg.verify_split_disjointness(split_a)
    assert check["is_disjoint"] is True
    assert check["leakage_count"] == 0
    manifest = reg.register_version("unit-ds", "v1", split_a)
    assert reg.object_store.verify_integrity(manifest.jsonl_uri, reg.object_store.compute_sha256(reg.object_store.resolve_uri(manifest.jsonl_uri).read_bytes()))


def test_gymnasium_environment_episode_replay() -> None:
    gen = SyntheticTaskGenerator(seed=9)
    agent_tasks = gen.generate_dataset(count=2, domains=["agentic_workflow"])
    env = create_environment(agent_tasks[0])
    obs, info = env.reset(seed=9)
    assert obs["step"] == 0
    assert info["environment_type"] == "agentic"
    _, reward, terminated, truncated, step_info = env.step(agent_tasks[0].reference_solution)
    assert terminated is True
    assert truncated is False
    assert reward == 1.0
    assert step_info["passed"] is True
    replay = env.get_replay()
    assert len(replay.steps) == 1
    assert replay.total_reward == 1.0


def test_mcp_server_permission_and_validation() -> None:
    mcp = EvalForgeMCPServer()
    ok = mcp.call_tool("calculator", {"expression": "(10 + 5) * 2"}, caller_role="agent")
    assert ok["ok"] is True
    assert ok["result"]["value"] == 30

    denied = mcp.call_tool("calculator", {"expression": "1+1"}, caller_role="untrusted_guest")
    assert denied["ok"] is False
    assert "permission_denied" in denied["error"]

    bad_args = mcp.call_tool("calculator", {}, caller_role="agent")
    assert bad_args["ok"] is False
    assert "invalid_arguments" in bad_args["error"]


@given(
    correctness=st.floats(min_value=0.0, max_value=1.0),
    efficiency=st.floats(min_value=0.0, max_value=1.0),
    passed=st.booleans(),
)
@settings(max_examples=80)
def test_property_reward_bounds_and_correctness_dominance(
    correctness: float, efficiency: float, passed: bool
) -> None:
    """Property test: rewards stay in [0, 1] and failed solutions never exceed 0.45."""
    engine = VerifiableRewardEngine()
    grade = GradeResult(
        passed=passed,
        correctness_score=correctness,
        constraint_score=1.0,
        efficiency_score=efficiency,
        grader_type="python_execution",
        grader_version="1.0.0",
    )
    cfg = RewardConfig()
    b1 = engine.compute(grade, cfg)
    b2 = engine.compute(grade, cfg)
    assert b1 == b2  # Deterministic
    assert cfg.min_reward <= b1.total_reward <= cfg.max_reward
    if not passed:
        assert b1.total_reward <= 0.45
