"""Contamination and deduplication engine: exact hash, MinHash LSH, TF-IDF semantic, benchmark overlap."""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass, field
from typing import Any

from datasketch import MinHash, MinHashLSH
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from evalforge.synthetic_data.schemas import SyntheticTask, ValidationStatus


@dataclass(frozen=True)
class ContaminationFinding:
    """Single contamination or duplicate finding."""

    task_id: str
    matched_task_id: str
    detection_method: str  # exact_hash | minhash_lsh | semantic_tfidf | benchmark_overlap
    similarity_score: float
    severity: str
    quarantined: bool = True
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ContaminationReport:
    """Dataset-level contamination scan summary and quality gate verdict."""

    total_tasks: int
    quarantined_count: int
    exact_duplicates: int
    near_duplicates: int
    semantic_matches: int
    benchmark_overlaps: int
    findings: list[ContaminationFinding]
    quality_gate_passed: bool


def _tokenize_shingles(text: str, k: int = 3) -> list[str]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    if len(words) < k:
        return words or ["_empty_"]
    return [" ".join(words[i : i + k]) for i in range(len(words) - k + 1)]


def _build_minhash(text: str, num_perm: int = 128) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    for shingle in _tokenize_shingles(text):
        mh.update(shingle.encode("utf-8"))
    return mh


class ContaminationDetector:
    """Detects exact, near-duplicate, semantic, and reference-benchmark overlap.

    Note: This detector operates over datasets and reference benchmark corpora
    available to the platform. It does not claim to guarantee absence of
    contamination inside closed third-party pretraining corpora.
    """

    def __init__(
        self,
        lsh_threshold: float = 0.72,
        semantic_threshold: float = 0.88,
        num_perm: int = 128,
        use_dense_embeddings: bool = False,
        embedding_model: str = "all-MiniLM-L6-v2",
    ) -> None:
        self.lsh_threshold = lsh_threshold
        self.semantic_threshold = semantic_threshold
        self.num_perm = num_perm
        self.use_dense_embeddings = use_dense_embeddings
        self.embedding_model = embedding_model
        self.embedding_backend = "tfidf_cosine"

    def _semantic_similarity_matrix(self, corpus: list[str]) -> Any:
        """Compute semantic cosine similarity via dense embeddings when enabled/installed, else TF-IDF."""
        if self.use_dense_embeddings:
            try:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(self.embedding_model)
                embeddings = model.encode(corpus, normalize_embeddings=True)
                self.embedding_backend = f"sentence_transformers:{self.embedding_model}"
                return cosine_similarity(embeddings)
            except ImportError:
                self.embedding_backend = "tfidf_cosine_fallback"
        self.embedding_backend = "tfidf_cosine"
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        matrix = vectorizer.fit_transform(corpus)
        return cosine_similarity(matrix)

    def scan(
        self,
        tasks: list[SyntheticTask],
        reference_benchmarks: list[dict[str, str]] | None = None,
        max_quarantine_ratio: float = 0.25,
    ) -> tuple[list[SyntheticTask], ContaminationReport]:
        """Run all four detection layers and quarantine flagged tasks."""
        findings: list[ContaminationFinding] = []
        quarantined_ids: set[str] = set()

        # 1. Exact normalized hash deduplication
        seen_by_hash: dict[str, str] = {}
        for task in tasks:
            if task.content_hash in seen_by_hash:
                matched = seen_by_hash[task.content_hash]
                quarantined_ids.add(task.task_id)
                findings.append(
                    ContaminationFinding(
                        task_id=task.task_id,
                        matched_task_id=matched,
                        detection_method="exact_hash",
                        similarity_score=1.0,
                        severity="critical",
                        details={"content_hash": task.content_hash},
                    )
                )
            else:
                seen_by_hash[task.content_hash] = task.task_id

        # 2. MinHash LSH near-duplicate detection
        lsh = MinHashLSH(threshold=self.lsh_threshold, num_perm=self.num_perm)
        minhashes: dict[str, MinHash] = {}
        for task in tasks:
            mh = _build_minhash(task.instruction, num_perm=self.num_perm)
            matches = [m for m in lsh.query(mh) if m != task.task_id]
            if matches and task.task_id not in quarantined_ids:
                best_match = matches[0]
                sim = float(mh.jaccard(minhashes[best_match]))
                if sim >= self.lsh_threshold:
                    quarantined_ids.add(task.task_id)
                    findings.append(
                        ContaminationFinding(
                            task_id=task.task_id,
                            matched_task_id=best_match,
                            detection_method="minhash_lsh",
                            similarity_score=round(sim, 4),
                            severity="high",
                            details={"jaccard": round(sim, 4)},
                        )
                    )
            if task.task_id not in minhashes:
                minhashes[task.task_id] = mh
                with contextlib.suppress(ValueError):
                    lsh.insert(task.task_id, mh)

        # 3. Semantic cosine similarity check (dense embeddings if enabled, else TF-IDF)
        if len(tasks) >= 2:
            corpus = [t.instruction for t in tasks]
            sim_matrix = self._semantic_similarity_matrix(corpus)
            for i in range(1, len(tasks)):
                if tasks[i].task_id in quarantined_ids:
                    continue
                for j in range(i):
                    score = float(sim_matrix[i, j])
                    if score >= self.semantic_threshold:
                        quarantined_ids.add(tasks[i].task_id)
                        findings.append(
                            ContaminationFinding(
                                task_id=tasks[i].task_id,
                                matched_task_id=tasks[j].task_id,
                                detection_method="semantic_tfidf",
                                similarity_score=round(score, 4),
                                severity="medium",
                                details={"cosine_similarity": round(score, 4)},
                            )
                        )
                        break

        # 4. External / held-out reference benchmark overlap
        if reference_benchmarks:
            ref_texts = [r["text"] for r in reference_benchmarks]
            ref_ids = [r["id"] for r in reference_benchmarks]
            all_texts = ref_texts + [t.instruction for t in tasks]
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
            mat = vec.fit_transform(all_texts)
            ref_mat = mat[: len(ref_texts)]
            task_mat = mat[len(ref_texts) :]
            cross_sim = cosine_similarity(task_mat, ref_mat)
            for idx, task in enumerate(tasks):
                best_j = int(cross_sim[idx].argmax())
                best_score = float(cross_sim[idx, best_j])
                if best_score >= 0.80:
                    quarantined_ids.add(task.task_id)
                    findings.append(
                        ContaminationFinding(
                            task_id=task.task_id,
                            matched_task_id=ref_ids[best_j],
                            detection_method="benchmark_overlap",
                            similarity_score=round(best_score, 4),
                            severity="critical",
                            details={"reference_benchmark_id": ref_ids[best_j]},
                        )
                    )

        updated_tasks = [
            t.model_copy(update={"validation_status": ValidationStatus.QUARANTINED})
            if t.task_id in quarantined_ids
            else t
            for t in tasks
        ]

        exact_c = sum(1 for f in findings if f.detection_method == "exact_hash")
        near_c = sum(1 for f in findings if f.detection_method == "minhash_lsh")
        sem_c = sum(1 for f in findings if f.detection_method == "semantic_tfidf")
        bench_c = sum(1 for f in findings if f.detection_method == "benchmark_overlap")
        ratio = len(quarantined_ids) / max(len(tasks), 1)
        gate_passed = ratio <= max_quarantine_ratio

        report = ContaminationReport(
            total_tasks=len(tasks),
            quarantined_count=len(quarantined_ids),
            exact_duplicates=exact_c,
            near_duplicates=near_c,
            semantic_matches=sem_c,
            benchmark_overlaps=bench_c,
            findings=findings,
            quality_gate_passed=gate_passed,
        )
        return updated_tasks, report
