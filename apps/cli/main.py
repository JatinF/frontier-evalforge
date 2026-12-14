"""Frontier EvalForge Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich import print as rprint

from evalforge.benchmarking.runner import run_local_benchmark_sync
from evalforge.contamination.detector import ContaminationDetector
from evalforge.datasets.registry import DatasetRegistry
from evalforge.synthetic_data.generator import SyntheticTaskGenerator
from evalforge.synthetic_data.validator import ReferenceSolutionValidator
from evalforge.taxonomy.engine import TaxonomyEngine

app = typer.Typer(help="Frontier EvalForge — Verifiable AI Training, RL & Evaluation CLI")


@app.command("generate")
def generate_cmd(
    name: str = typer.Option("evalforge-cli", help="Dataset name"),
    version: str = typer.Option("v1.0.0", help="Dataset version"),
    count: int = typer.Option(50, help="Number of tasks to generate"),
    seed: int = typer.Option(42, help="Deterministic RNG seed"),
) -> None:
    """Generate, validate, scan for contamination, and register a synthetic dataset."""
    gen = SyntheticTaskGenerator(seed=seed, dataset_version=version)
    tasks = gen.generate_dataset(count=count)
    validated, val_rep = ReferenceSolutionValidator().validate_batch(tasks)
    scanned, contam_rep = ContaminationDetector().scan(validated)
    registry = DatasetRegistry()
    split_tasks = registry.assign_splits(scanned)
    manifest = registry.register_version(name=name, version=version, tasks=split_tasks)
    cov = TaxonomyEngine().compute_coverage(split_tasks)
    rprint(
        json.dumps(
            {
                "dataset": f"{manifest.name}@{manifest.version}",
                "manifest_hash": manifest.manifest_hash,
                "task_count": manifest.task_count,
                "splits": manifest.splits,
                "validated": val_rep.validated,
                "quarantined": contam_rep.quarantined_count,
                "covered_subcategories": cov["covered_subcategories"],
            },
            indent=2,
        )
    )


@app.command("benchmark")
def benchmark_cmd(
    dataset_size: int = typer.Option(1000, help="Total synthetic tasks to generate"),
    eval_sample_size: int = typer.Option(40, help="Sample size for distributed evaluation"),
    output: Path | None = typer.Option(None, help="Optional JSON output path"),
) -> None:
    """Run local throughput, coverage, contamination, and scaling benchmarks."""
    result = run_local_benchmark_sync(
        dataset_size=dataset_size,
        eval_sample_size=eval_sample_size,
    )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    rprint(json.dumps(result, indent=2))


if __name__ == "__main__":
    app()
