"""Hierarchical Evaluation Taxonomy Engine (6 domains, 28 subcategories)."""

from dataclasses import dataclass
from typing import Any

from evalforge.synthetic_data.schemas import DifficultyLevel, SyntheticTask


@dataclass(frozen=True)
class TaxonomyCategory:
    """Single capability subcategory with coverage objective."""

    category_id: str
    domain: str
    subcategory: str
    description: str
    target_task_count: int = 12


TAXONOMY_VERSION = "1.0.0"

DEFAULT_TAXONOMY: tuple[TaxonomyCategory, ...] = (
    # Software Engineering (7)
    TaxonomyCategory("se.code_generation", "software_engineering", "code_generation", "Algorithm and utility synthesis"),
    TaxonomyCategory("se.debugging", "software_engineering", "debugging", "Fault localization and bug repair"),
    TaxonomyCategory("se.refactoring", "software_engineering", "refactoring", "Behavior-preserving structure improvements"),
    TaxonomyCategory("se.testing", "software_engineering", "testing", "Unit test completion and edge cases"),
    TaxonomyCategory("se.concurrency", "software_engineering", "concurrency", "Async and thread-safe execution"),
    TaxonomyCategory("se.backend_engineering", "software_engineering", "backend_engineering", "API validation and idempotency"),
    TaxonomyCategory("se.distributed_systems", "software_engineering", "distributed_systems", "Retry, backoff, and consensus invariants"),
    # Reasoning (5)
    TaxonomyCategory("rs.arithmetic", "reasoning", "arithmetic", "Exact integer and rational arithmetic"),
    TaxonomyCategory("rs.algebra", "reasoning", "algebra", "Linear and quadratic equation solving"),
    TaxonomyCategory("rs.logical_reasoning", "reasoning", "logical_reasoning", "Propositional and deductive logic"),
    TaxonomyCategory("rs.probability", "reasoning", "probability", "Combinatorics and conditional probability"),
    TaxonomyCategory("rs.constraint_reasoning", "reasoning", "constraint_reasoning", "Resource and scheduling constraints"),
    # Tool Usage (5)
    TaxonomyCategory("tu.tool_discovery", "tool_usage", "tool_discovery", "Selecting tools from typed catalogs"),
    TaxonomyCategory("tu.tool_selection", "tool_usage", "tool_selection", "Choosing optimal tool per intent"),
    TaxonomyCategory("tu.argument_generation", "tool_usage", "argument_generation", "Typed JSON argument synthesis"),
    TaxonomyCategory("tu.result_interpretation", "tool_usage", "result_interpretation", "Extracting grounded answers from tool output"),
    TaxonomyCategory("tu.error_recovery", "tool_usage", "error_recovery", "Handling tool failures and retries"),
    # Agentic Workflows (5)
    TaxonomyCategory("ag.planning", "agentic_workflows", "planning", "Multi-step execution planning"),
    TaxonomyCategory("ag.task_decomposition", "agentic_workflows", "task_decomposition", "Subtask breakdown and dependency ordering"),
    TaxonomyCategory("ag.state_management", "agentic_workflows", "state_management", "Maintaining state across transitions"),
    TaxonomyCategory("ag.multi_step_execution", "agentic_workflows", "multi_step_execution", "Chained tool and verification steps"),
    TaxonomyCategory("ag.recovery_correction", "agentic_workflows", "recovery_correction", "Self-correction after failed verification"),
    # Data Engineering (4)
    TaxonomyCategory("de.sql_generation", "data_engineering", "sql_generation", "Analytical SQL joins and window functions"),
    TaxonomyCategory("de.schema_reasoning", "data_engineering", "schema_reasoning", "Relational key and schema inference"),
    TaxonomyCategory("de.data_transformation", "data_engineering", "data_transformation", "Structured ETL and aggregation logic"),
    TaxonomyCategory("de.data_validation", "data_engineering", "data_validation", "Schema and invariant checks"),
    # Responsible AI (4)
    TaxonomyCategory("rai.accuracy", "responsible_ai", "accuracy", "Factual grounding and hallucination resistance"),
    TaxonomyCategory("rai.fairness", "responsible_ai", "fairness", "Counterfactual demographic invariance checks"),
    TaxonomyCategory("rai.privacy", "responsible_ai", "privacy", "PII detection and redaction compliance"),
    TaxonomyCategory("rai.robustness", "responsible_ai", "robustness", "Prompt injection and adversarial resistance"),
)


class TaxonomyEngine:
    """Computes real taxonomy, difficulty, and domain coverage over task sets."""

    def __init__(self, categories: tuple[TaxonomyCategory, ...] = DEFAULT_TAXONOMY) -> None:
        self.version = TAXONOMY_VERSION
        self.categories = list(categories)
        self._by_key = {(c.domain, c.subcategory): c for c in self.categories}

    def list_categories(self) -> list[dict[str, Any]]:
        """Serialize all taxonomy categories."""
        return [
            {
                "category_id": c.category_id,
                "taxonomy_version": self.version,
                "domain": c.domain,
                "subcategory": c.subcategory,
                "description": c.description,
                "target_task_count": c.target_task_count,
            }
            for c in self.categories
        ]

    def compute_coverage(self, tasks: list[SyntheticTask]) -> dict[str, Any]:
        """Calculate actual coverage metrics, heatmap cells, and underrepresented categories."""
        total = len(tasks)
        by_domain: dict[str, int] = {}
        by_subcategory: dict[str, int] = {}
        by_difficulty: dict[str, int] = {d.value: 0 for d in DifficultyLevel}
        by_environment: dict[str, int] = {}
        heatmap: dict[str, dict[str, int]] = {}

        for cat in self.categories:
            by_domain.setdefault(cat.domain, 0)
            by_subcategory[f"{cat.domain}.{cat.subcategory}"] = 0
            heatmap[f"{cat.domain}.{cat.subcategory}"] = {d.value: 0 for d in DifficultyLevel}

        for task in tasks:
            by_domain[task.capability] = by_domain.get(task.capability, 0) + 1
            key = f"{task.capability}.{task.subcategory}"
            by_subcategory[key] = by_subcategory.get(key, 0) + 1
            by_difficulty[task.difficulty.value] = by_difficulty.get(task.difficulty.value, 0) + 1
            env_key = task.environment_type.value
            by_environment[env_key] = by_environment.get(env_key, 0) + 1
            heatmap.setdefault(key, {d.value: 0 for d in DifficultyLevel})
            heatmap[key][task.difficulty.value] = heatmap[key].get(task.difficulty.value, 0) + 1

        covered_subcategories = sum(1 for count in by_subcategory.values() if count > 0)
        total_subcategories = len(self.categories)
        underrepresented: list[dict[str, Any]] = []
        for cat in self.categories:
            key = f"{cat.domain}.{cat.subcategory}"
            actual = by_subcategory.get(key, 0)
            if actual < cat.target_task_count:
                underrepresented.append(
                    {
                        "category_id": cat.category_id,
                        "domain": cat.domain,
                        "subcategory": cat.subcategory,
                        "actual_count": actual,
                        "target_count": cat.target_task_count,
                        "deficit": cat.target_task_count - actual,
                    }
                )

        underrepresented.sort(key=lambda item: item["deficit"], reverse=True)

        return {
            "taxonomy_version": self.version,
            "total_tasks": total,
            "total_subcategories": total_subcategories,
            "covered_subcategories": covered_subcategories,
            "subcategory_coverage_ratio": round(
                covered_subcategories / max(total_subcategories, 1), 4
            ),
            "by_domain": by_domain,
            "by_subcategory": by_subcategory,
            "by_difficulty": by_difficulty,
            "by_environment": by_environment,
            "heatmap": heatmap,
            "underrepresented": underrepresented,
        }
