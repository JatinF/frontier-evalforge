"""Content-addressed local object storage with SHA-256 integrity verification."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evalforge.configuration.settings import get_settings


@dataclass(frozen=True)
class StoredArtifact:
    """Metadata returned after storing an immutable artifact."""

    uri: str
    content_hash: str
    size_bytes: int
    path: Path


class ObjectStore:
    """Local filesystem object store compatible with S3/MinIO URI semantics."""

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = root_dir or get_settings().object_store_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_sha256(data: bytes) -> str:
        """Compute deterministic SHA-256 digest."""
        return hashlib.sha256(data).hexdigest()

    def put_bytes(
        self,
        namespace: str,
        filename: str,
        data: bytes,
        *,
        overwrite: bool = False,
    ) -> StoredArtifact:
        """Store raw bytes under namespace (write-once by default to enforce immutability)."""
        digest = self.compute_sha256(data)
        target_dir = self.root_dir / namespace
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / filename
        if target_path.exists() and not overwrite:
            existing_hash = self.compute_sha256(target_path.read_bytes())
            if existing_hash != digest:
                raise FileExistsError(
                    f"Immutable artifact collision at {namespace}/{filename}; overwrite is disabled"
                )
        else:
            target_path.write_bytes(data)
        return StoredArtifact(
            uri=f"local://{namespace}/{filename}",
            content_hash=digest,
            size_bytes=len(data),
            path=target_path,
        )

    def put_json(
        self, namespace: str, filename: str, payload: Any, *, overwrite: bool = False
    ) -> StoredArtifact:
        """Serialize JSON deterministically and store."""
        encoded = json.dumps(payload, sort_keys=True, indent=2).encode("utf-8")
        return self.put_bytes(namespace, filename, encoded, overwrite=overwrite)

    def put_jsonl(
        self,
        namespace: str,
        filename: str,
        records: list[dict[str, Any]],
        *,
        overwrite: bool = False,
    ) -> StoredArtifact:
        """Store newline-delimited JSON records."""
        lines = [json.dumps(r, sort_keys=True) for r in records]
        encoded = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
        return self.put_bytes(namespace, filename, encoded, overwrite=overwrite)

    def resolve_uri(self, uri: str) -> Path:
        """Resolve local:// URI to filesystem path safely."""
        prefix = "local://"
        if not uri.startswith(prefix):
            raise ValueError(f"Unsupported object store URI: {uri}")
        rel = Path(uri[len(prefix) :])
        resolved = (self.root_dir / rel).resolve()
        root_resolved = self.root_dir.resolve()
        if not str(resolved).startswith(str(root_resolved)):
            raise ValueError("Path traversal detected in object store URI")
        return resolved

    def verify_integrity(self, uri: str, expected_hash: str) -> bool:
        """Verify stored artifact matches its recorded SHA-256 fingerprint."""
        path = self.resolve_uri(uri)
        if not path.exists():
            return False
        return self.compute_sha256(path.read_bytes()) == expected_hash
