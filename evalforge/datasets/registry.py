"""Immutable dataset registry, deterministic split manager, and Parquet/JSONL exporter."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from evalforge.persistence.object_store import ObjectStore
from evalforge.synthetic_data.schemas import SyntheticTask, ValidationStatus


@dataclass
class DatasetManifest:
    """Immutable versioned dataset manifest with cryptographic fingerprint."""

    name: str
    version: str
    task_count: int
    splits: dict[str, int]
    manifest_hash: str
    jsonl_uri: str
    parquet_uri: str
    manifest_uri: str
    license_name: str
    created_at: str


class DatasetRegistry:
    """Manages immutable dataset versions, stratified splits, and integrity manifests."""

    def __init__(self, object_store: ObjectStore | None = None) -> None:
        self.object_store = object_store or ObjectStore()

    def assign_splits(
        self,
        tasks: list[SyntheticTask],
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        eval_ratio: float = 0.2,
        group_aware: bool = True,
    ) -> list[SyntheticTask]:
        """Deterministically partition tasks into train/val/eval.

        When `group_aware=True`, tasks sharing the same `(capability, subcategory, template_id)`
        family are bucketed together so parameterized template variants do not leak across splits.
        """
        total_ratio = train_ratio + val_ratio + eval_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError("Split ratios must sum to 1.0")

        assigned: list[SyntheticTask] = []
        for task in tasks:
            if task.validation_status == ValidationStatus.QUARANTINED:
                assigned.append(task.model_copy(update={"split": "quarantined"}))
                continue
            if group_aware and task.provenance.template_id:
                family_key = (
                    f"{task.capability}:{task.subcategory}:{task.provenance.template_id}"
                ).encode()
                key_hash = hashlib.sha256(family_key).hexdigest()
            else:
                key_hash = task.content_hash
            bucket = int(key_hash[:8], 16) / 0xFFFFFFFF
            if bucket < train_ratio:
                split = "train"
            elif bucket < train_ratio + val_ratio:
                split = "val"
            else:
                split = "eval"
            assigned.append(task.model_copy(update={"split": split}))
        return assigned

    def verify_split_disjointness(self, tasks: list[SyntheticTask]) -> dict[str, Any]:
        """Verify zero content_hash overlap across train, val, and eval partitions."""
        hashes_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "eval": set()}
        for t in tasks:
            if t.split in hashes_by_split:
                hashes_by_split[t.split].add(t.content_hash)

        overlaps = {
            "train_val": sorted(hashes_by_split["train"] & hashes_by_split["val"]),
            "train_eval": sorted(hashes_by_split["train"] & hashes_by_split["eval"]),
            "val_eval": sorted(hashes_by_split["val"] & hashes_by_split["eval"]),
        }
        leakage_count = sum(len(v) for v in overlaps.values())
        return {
            "is_disjoint": leakage_count == 0,
            "leakage_count": leakage_count,
            "overlaps": overlaps,
        }

    def register_version(
        self,
        name: str,
        version: str,
        tasks: list[SyntheticTask],
        license_name: str = "Apache-2.0",
        export_dir: Path | None = None,
    ) -> DatasetManifest:
        """Persist immutable JSONL, Parquet, and SHA-256 manifest for a dataset version."""
        records = [t.model_dump(mode="json") for t in tasks]
        splits: dict[str, int] = {}
        for t in tasks:
            splits[t.split] = splits.get(t.split, 0) + 1

        namespace = f"datasets/{name}/{version}"
        jsonl_art = self.object_store.put_jsonl(namespace, "tasks.jsonl", records)

        # Export Parquet artifact
        df = pd.DataFrame(
            [
                {
                    "task_id": r["task_id"],
                    "dataset_version": r["dataset_version"],
                    "capability": r["capability"],
                    "subcategory": r["subcategory"],
                    "difficulty": r["difficulty"],
                    "environment_type": r["environment_type"],
                    "instruction": r["instruction"],
                    "reference_solution": r["reference_solution"],
                    "validation_status": r["validation_status"],
                    "split": r["split"],
                    "content_hash": r["content_hash"],
                    "grader_config_json": json.dumps(r["grader_config"], sort_keys=True),
                    "reward_config_json": json.dumps(r["reward_config"], sort_keys=True),
                }
                for r in records
            ]
        )
        parquet_path = self.object_store.root_dir / namespace / "tasks.parquet"
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(parquet_path, index=False)
        parquet_bytes = parquet_path.read_bytes()
        parquet_hash = self.object_store.compute_sha256(parquet_bytes)
        parquet_uri = f"local://{namespace}/tasks.parquet"

        created_at = datetime.now(UTC).isoformat()
        manifest_payload: dict[str, Any] = {
            "name": name,
            "version": version,
            "task_count": len(tasks),
            "splits": splits,
            "license_name": license_name,
            "jsonl_uri": jsonl_art.uri,
            "jsonl_sha256": jsonl_art.content_hash,
            "parquet_uri": parquet_uri,
            "parquet_sha256": parquet_hash,
            "task_hashes": sorted(t.content_hash for t in tasks),
            "created_at": created_at,
        }
        manifest_hash = hashlib.sha256(
            json.dumps(
                {k: v for k, v in manifest_payload.items() if k != "created_at"},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        manifest_payload["manifest_hash"] = manifest_hash
        manifest_art = self.object_store.put_json(namespace, "manifest.json", manifest_payload)

        if export_dir is not None:
            export_dir.mkdir(parents=True, exist_ok=True)
            (export_dir / f"{name}-{version}-manifest.json").write_text(
                json.dumps(manifest_payload, indent=2), encoding="utf-8"
            )

        return DatasetManifest(
            name=name,
            version=version,
            task_count=len(tasks),
            splits=splits,
            manifest_hash=manifest_hash,
            jsonl_uri=jsonl_art.uri,
            parquet_uri=parquet_uri,
            manifest_uri=manifest_art.uri,
            license_name=license_name,
            created_at=created_at,
        )
