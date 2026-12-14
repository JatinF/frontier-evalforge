"""LangGraph stateful agentic orchestration for the EvalForge improvement lifecycle."""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from evalforge.contamination.detector import ContaminationDetector
from evalforge.evaluation.harness import EvaluationHarness, TaskEvaluationOutcome
from evalforge.model_adapters.adapters import DeterministicDevAdapter, ModelAdapter
from evalforge.synthetic_data.generator import SyntheticTaskGenerator
from evalforge.synthetic_data.schemas import SyntheticTask, ValidationStatus
from evalforge.synthetic_data.validator import ReferenceSolutionValidator
from evalforge.taxonomy.engine import TaxonomyEngine


class LifecycleState(TypedDict, total=False):
    """Persistent state flowing through the LangGraph orchestration graph."""

    seed: int
    task_count: int
    max_action_budget: int
    actions_taken: int
    tasks: list[SyntheticTask]
    validated_tasks: list[SyntheticTask]
    clean_tasks: list[SyntheticTask]
    contamination_summary: dict[str, Any]
    taxonomy_coverage: dict[str, Any]
    outcomes: list[TaskEvaluationOutcome]
    capability_gaps: list[dict[str, Any]]
    targeted_tasks: list[SyntheticTask]
    trace: list[dict[str, Any]]


def build_evalforge_graph(adapter: ModelAdapter | None = None) -> Any:
    """Compile a LangGraph StateGraph orchestrating generation -> validation -> eval -> gap loop."""
    model_adapter = adapter or DeterministicDevAdapter()
    validator = ReferenceSolutionValidator()
    detector = ContaminationDetector()
    taxonomy = TaxonomyEngine()
    harness = EvaluationHarness()

    def generate_node(state: LifecycleState) -> LifecycleState:
        gen = SyntheticTaskGenerator(seed=state.get("seed", 42))
        tasks = gen.generate_dataset(count=state.get("task_count", 30))
        trace = list(state.get("trace", []))
        trace.append({"stage": "task_generation", "generated": len(tasks)})
        return {
            "tasks": tasks,
            "actions_taken": state.get("actions_taken", 0) + 1,
            "trace": trace,
        }

    def validate_node(state: LifecycleState) -> LifecycleState:
        validated, report = validator.validate_batch(state.get("tasks", []))
        passing = [t for t in validated if t.validation_status == ValidationStatus.VALIDATED]
        trace = list(state.get("trace", []))
        trace.append(
            {
                "stage": "reference_validation",
                "validated": report.validated,
                "rejected": report.rejected,
            }
        )
        return {
            "validated_tasks": passing,
            "actions_taken": state.get("actions_taken", 0) + 1,
            "trace": trace,
        }

    def contamination_node(state: LifecycleState) -> LifecycleState:
        scanned, report = detector.scan(state.get("validated_tasks", []))
        clean = [t for t in scanned if t.validation_status != ValidationStatus.QUARANTINED]
        cov = taxonomy.compute_coverage(clean)
        trace = list(state.get("trace", []))
        trace.append(
            {
                "stage": "contamination_and_taxonomy",
                "clean_tasks": len(clean),
                "quarantined": report.quarantined_count,
                "covered_subcategories": cov["covered_subcategories"],
            }
        )
        return {
            "clean_tasks": clean,
            "contamination_summary": {
                "quarantined": report.quarantined_count,
                "exact": report.exact_duplicates,
                "near": report.near_duplicates,
                "semantic": report.semantic_matches,
                "quality_gate_passed": report.quality_gate_passed,
            },
            "taxonomy_coverage": cov,
            "actions_taken": state.get("actions_taken", 0) + 1,
            "trace": trace,
        }

    def evaluate_node(state: LifecycleState) -> LifecycleState:
        outcomes = [harness.evaluate_task(t, model_adapter) for t in state.get("clean_tasks", [])]
        summary = harness.summarize(
            outcomes, model_adapter.model_identifier, model_adapter.execution_mode
        )
        gaps: list[dict[str, Any]] = []
        for cap, stats in summary.by_capability.items():
            if stats["pass_rate"] < 0.80:
                gaps.append(
                    {
                        "capability": cap,
                        "pass_rate": stats["pass_rate"],
                        "sample_count": stats["total"],
                        "difficulty": "medium",
                    }
                )
        trace = list(state.get("trace", []))
        trace.append(
            {
                "stage": "evaluation_and_gap_analysis",
                "pass_rate": summary.pass_rate,
                "mean_reward": summary.mean_reward,
                "gaps_found": len(gaps),
            }
        )
        return {
            "outcomes": outcomes,
            "capability_gaps": gaps,
            "actions_taken": state.get("actions_taken", 0) + 1,
            "trace": trace,
        }

    def targeted_curation_node(state: LifecycleState) -> LifecycleState:
        gen = SyntheticTaskGenerator(seed=state.get("seed", 42) + 999)
        targeted = gen.generate_targeted_tasks(state.get("capability_gaps", []), tasks_per_gap=3)
        trace = list(state.get("trace", []))
        trace.append({"stage": "targeted_curation", "generated_targeted": len(targeted)})
        return {
            "targeted_tasks": targeted,
            "actions_taken": state.get("actions_taken", 0) + 1,
            "trace": trace,
        }

    def route_after_eval(state: LifecycleState) -> str:
        budget = state.get("max_action_budget", 10)
        if state.get("actions_taken", 0) >= budget:
            return END
        if state.get("capability_gaps"):
            return "targeted_curation"
        return END

    graph = StateGraph(LifecycleState)
    graph.add_node("generate", generate_node)
    graph.add_node("validate", validate_node)
    graph.add_node("contamination", contamination_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("targeted_curation", targeted_curation_node)

    graph.add_edge(START, "generate")
    graph.add_edge("generate", "validate")
    graph.add_edge("validate", "contamination")
    graph.add_edge("contamination", "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        route_after_eval,
        {"targeted_curation": "targeted_curation", END: END},
    )
    graph.add_edge("targeted_curation", END)
    return graph.compile()
