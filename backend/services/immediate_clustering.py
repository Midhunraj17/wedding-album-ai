"""Conservative, in-memory incremental face clustering for Wedding Album AI.

This module intentionally does not persist data. Persistence is introduced in
Phase 6. Similarity values are ranking signals, never identity probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from threading import RLock
from typing import Iterable
from uuid import uuid4

import numpy as np

from backend.services.embedding_normalizer import NormalizedFaceEmbedding


class ClusteringError(Exception):
    """Base exception for clustering errors."""


class InvalidEmbeddingError(ClusteringError):
    """Raised when an embedding is malformed or incompatible."""


class DuplicateFaceError(ClusteringError):
    """Raised when a face identifier is assigned more than once."""


class AssignmentStatus(str, Enum):
    CREATED = "created"
    ASSIGNED = "assigned"
    REVIEW = "review"


@dataclass(frozen=True)
class ClusteringConfig:
    embedding_dimension: int = 512
    match_threshold: float = 0.58
    review_threshold: float = 0.42
    minimum_margin: float = 0.07
    minimum_confidence: float = 0.55
    recommended_confidence: float = 0.75
    max_exemplars_per_cluster: int = 5
    top_k_exemplars: int = 2
    representative_weight: float = 0.65
    exemplar_weight: float = 0.35
    norm_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        if isinstance(self.embedding_dimension, bool) or self.embedding_dimension <= 0:
            raise ValueError("embedding_dimension must be a positive integer")
        for name in ("match_threshold", "review_threshold", "minimum_margin", "minimum_confidence", "recommended_confidence"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and between 0 and 1")
        if self.review_threshold > self.match_threshold:
            raise ValueError("review_threshold cannot exceed match_threshold")
        if self.recommended_confidence < self.minimum_confidence:
            raise ValueError("recommended_confidence cannot be below minimum_confidence")
        if isinstance(self.max_exemplars_per_cluster, bool) or self.max_exemplars_per_cluster < 1:
            raise ValueError("max_exemplars_per_cluster must be at least 1")
        if isinstance(self.top_k_exemplars, bool) or self.top_k_exemplars < 1:
            raise ValueError("top_k_exemplars must be at least 1")
        if self.top_k_exemplars > self.max_exemplars_per_cluster:
            raise ValueError("top_k_exemplars cannot exceed max_exemplars_per_cluster")
        if not np.isclose(self.representative_weight + self.exemplar_weight, 1.0):
            raise ValueError("representative_weight and exemplar_weight must sum to 1")
        if self.representative_weight < 0 or self.exemplar_weight < 0:
            raise ValueError("similarity weights cannot be negative")
        if not np.isfinite(self.norm_tolerance) or self.norm_tolerance <= 0:
            raise ValueError("norm_tolerance must be finite and positive")


@dataclass(frozen=True)
class ClusterExemplar:
    embedding: NormalizedFaceEmbedding
    face_id: str | None
    quality: float
    added_at: datetime


@dataclass(frozen=True)
class FaceCluster:
    cluster_id: str
    model_name: str
    dimension: int
    face_count: int
    representative: NormalizedFaceEmbedding
    exemplars: tuple[ClusterExemplar, ...]
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class ClusterCandidate:
    cluster_id: str
    similarity: float


@dataclass(frozen=True)
class FaceAssignment:
    status: AssignmentStatus
    face_id: str | None
    cluster_id: str | None
    best_similarity: float | None
    second_best_similarity: float | None
    margin: float | None
    reason: str
    candidates: tuple[ClusterCandidate, ...] = ()

    @property
    def is_assigned(self) -> bool:
        return self.status in (AssignmentStatus.CREATED, AssignmentStatus.ASSIGNED)


@dataclass(frozen=True)
class ClusteringSummary:
    total_faces_seen: int
    assigned_faces: int
    created_clusters: int
    review_faces: int
    cluster_count: int


class ImmediateFaceClusterer:
    """Assign normalized face embeddings to clusters with conservative safeguards.

    Cluster representatives are immutable anchors. New accepted faces can enter
    a bounded exemplar set, but never move the representative/centroid. This
    avoids the classic centroid-drift failure mode.
    """

    def __init__(self, config: ClusteringConfig | None = None) -> None:
        self.config = config or ClusteringConfig()
        self._clusters: dict[str, FaceCluster] = {}
        self._face_assignments: dict[str, FaceAssignment] = {}
        self._review_queue: list[tuple[NormalizedFaceEmbedding, str | None, str]] = []
        self._total_faces_seen = 0
        self._assigned_faces = 0
        self._created_clusters = 0
        self._review_faces = 0
        self._lock = RLock()

    @property
    def clusters(self) -> tuple[FaceCluster, ...]:
        with self._lock:
            return tuple(self._clusters.values())

    @property
    def review_queue(self) -> tuple[tuple[NormalizedFaceEmbedding, str | None, str], ...]:
        with self._lock:
            return tuple(self._review_queue)

    @property
    def summary(self) -> ClusteringSummary:
        with self._lock:
            return ClusteringSummary(
                total_faces_seen=self._total_faces_seen,
                assigned_faces=self._assigned_faces,
                created_clusters=self._created_clusters,
                review_faces=self._review_faces,
                cluster_count=len(self._clusters),
            )

    def get_cluster(self, cluster_id: str) -> FaceCluster:
        with self._lock:
            try:
                return self._clusters[cluster_id]
            except KeyError as exc:
                raise KeyError(f"Unknown cluster_id: {cluster_id}") from exc

    def get_assignment(self, face_id: str) -> FaceAssignment:
        with self._lock:
            try:
                return self._face_assignments[face_id]
            except KeyError as exc:
                raise KeyError(f"Unknown face_id: {face_id}") from exc

    def _validate_embedding(self, embedding: NormalizedFaceEmbedding) -> None:
        if not isinstance(embedding, NormalizedFaceEmbedding):
            raise TypeError("Input must be a NormalizedFaceEmbedding instance")
        vector = embedding.vector
        if not isinstance(vector, np.ndarray) or vector.dtype != np.float32 or vector.ndim != 1:
            raise InvalidEmbeddingError("Embedding vector must be a one-dimensional float32 NumPy array")
        if vector.shape != (self.config.embedding_dimension,) or embedding.dimension != self.config.embedding_dimension:
            raise InvalidEmbeddingError(f"Embedding must have dimension {self.config.embedding_dimension}")
        if not np.isfinite(vector).all():
            raise InvalidEmbeddingError("Embedding contains NaN or infinite values")
        norm = float(np.linalg.norm(vector.astype(np.float64)))
        if not np.isfinite(norm) or abs(norm - 1.0) > self.config.norm_tolerance:
            raise InvalidEmbeddingError("Embedding must be L2-normalized")
        if not isinstance(embedding.model_name, str) or not embedding.model_name.strip():
            raise InvalidEmbeddingError("Embedding model_name must be non-empty")
        if not np.isfinite(embedding.confidence) or not 0.0 <= embedding.confidence <= 1.0:
            raise InvalidEmbeddingError("Embedding confidence must be between 0 and 1")
        if not np.isfinite(embedding.normalized_norm) or abs(embedding.normalized_norm - 1.0) > self.config.norm_tolerance:
            raise InvalidEmbeddingError("Embedding normalization metadata is invalid")

    @staticmethod
    def _safe_embedding_copy(embedding: NormalizedFaceEmbedding) -> NormalizedFaceEmbedding:
        vector = np.array(embedding.vector, dtype=np.float32, order="C", copy=True)
        vector.setflags(write=False)
        return replace(embedding, vector=vector)

    def _similarity(self, first: np.ndarray, second: np.ndarray) -> float:
        # Float64 accumulation keeps ranking stable for float32 stored vectors.
        return float(np.clip(np.dot(first.astype(np.float64), second.astype(np.float64)), -1.0, 1.0))

    def _score_cluster(self, embedding: NormalizedFaceEmbedding, cluster: FaceCluster) -> float:
        representative_score = self._similarity(embedding.vector, cluster.representative.vector)
        exemplar_scores = sorted(
            (self._similarity(embedding.vector, item.embedding.vector) for item in cluster.exemplars),
            reverse=True,
        )
        top = exemplar_scores[: self.config.top_k_exemplars]
        exemplar_score = float(np.mean(top)) if top else representative_score
        return float(
            self.config.representative_weight * representative_score
            + self.config.exemplar_weight * exemplar_score
        )

    def _make_review(self, embedding: NormalizedFaceEmbedding, face_id: str | None, reason: str,
                     candidates: tuple[ClusterCandidate, ...] = ()) -> FaceAssignment:
        assignment = FaceAssignment(
            status=AssignmentStatus.REVIEW, face_id=face_id, cluster_id=None,
            best_similarity=candidates[0].similarity if candidates else None,
            second_best_similarity=candidates[1].similarity if len(candidates) > 1 else None,
            margin=(candidates[0].similarity - candidates[1].similarity) if len(candidates) > 1 else None,
            reason=reason, candidates=candidates,
        )
        self._review_queue.append((self._safe_embedding_copy(embedding), face_id, reason))
        self._review_faces += 1
        if face_id is not None:
            self._face_assignments[face_id] = assignment
        return assignment

    def _create_cluster(self, embedding: NormalizedFaceEmbedding, face_id: str | None) -> FaceAssignment:
        now = datetime.now(timezone.utc)
        cluster_id = str(uuid4())
        stored = self._safe_embedding_copy(embedding)
        exemplar = ClusterExemplar(stored, face_id, float(embedding.confidence), now)
        self._clusters[cluster_id] = FaceCluster(
            cluster_id=cluster_id, model_name=embedding.model_name,
            dimension=embedding.dimension, face_count=1,
            representative=stored, exemplars=(exemplar,),
            created_at=now, updated_at=now,
        )
        assignment = FaceAssignment(
            status=AssignmentStatus.CREATED, face_id=face_id, cluster_id=cluster_id,
            best_similarity=None, second_best_similarity=None, margin=None,
            reason="No sufficiently similar existing cluster; created a new cluster.",
        )
        self._created_clusters += 1
        self._assigned_faces += 1
        if face_id is not None:
            self._face_assignments[face_id] = assignment
        return assignment

    def _add_to_cluster(self, cluster: FaceCluster, embedding: NormalizedFaceEmbedding,
                        face_id: str | None, best: float, second: float | None) -> FaceAssignment:
        now = datetime.now(timezone.utc)
        stored = self._safe_embedding_copy(embedding)
        exemplars = list(cluster.exemplars)
        # Only add sufficiently confident examples; keep the representative as
        # the first, permanent anchor and retain the best remaining examples.
        if embedding.confidence >= self.config.recommended_confidence:
            exemplars.append(ClusterExemplar(stored, face_id, float(embedding.confidence), now))
            anchor = exemplars[0]
            remaining = sorted(exemplars[1:], key=lambda item: (item.quality, item.added_at), reverse=True)
            exemplars = [anchor] + remaining[: self.config.max_exemplars_per_cluster - 1]
        updated = replace(
            cluster, face_count=cluster.face_count + 1,
            exemplars=tuple(exemplars), updated_at=now,
        )
        self._clusters[cluster.cluster_id] = updated
        assignment = FaceAssignment(
            status=AssignmentStatus.ASSIGNED, face_id=face_id, cluster_id=cluster.cluster_id,
            best_similarity=best, second_best_similarity=second,
            margin=(best - second) if second is not None else None,
            reason="Best cluster passed the match threshold and ambiguity margin.",
        )
        self._assigned_faces += 1
        if face_id is not None:
            self._face_assignments[face_id] = assignment
        return assignment

    def assign(self, embedding: NormalizedFaceEmbedding, face_id: str | None = None) -> FaceAssignment:
        """Assign one face. A low-confidence or ambiguous face is sent to review."""
        self._validate_embedding(embedding)
        if face_id is not None and (not isinstance(face_id, str) or not face_id.strip()):
            raise ValueError("face_id must be a non-empty string or None")
        with self._lock:
            if face_id is not None and face_id in self._face_assignments:
                raise DuplicateFaceError(f"Face '{face_id}' has already been processed")
            self._total_faces_seen += 1
            if embedding.confidence < self.config.minimum_confidence:
                return self._make_review(embedding, face_id, "Embedding confidence is below the automatic-assignment minimum.")
            if not self._clusters:
                return self._create_cluster(embedding, face_id)

            candidates = [
                ClusterCandidate(cluster.cluster_id, self._score_cluster(embedding, cluster))
                for cluster in self._clusters.values()
                if cluster.model_name == embedding.model_name and cluster.dimension == embedding.dimension
            ]
            candidates.sort(key=lambda item: (-item.similarity, item.cluster_id))
            ranked = tuple(candidates[:2])
            if not candidates:
                return self._make_review(embedding, face_id, "No clusters use a compatible embedding model.")
            best = candidates[0].similarity
            second = candidates[1].similarity if len(candidates) > 1 else None
            margin = best - second if second is not None else float("inf")

            if best >= self.config.match_threshold and margin >= self.config.minimum_margin:
                return self._add_to_cluster(self._clusters[candidates[0].cluster_id], embedding, face_id, best, second)
            if best >= self.config.review_threshold:
                reason = (
                    "Top cluster candidates are too close; manual review is required."
                    if best >= self.config.match_threshold and margin < self.config.minimum_margin
                    else "Similarity is in the review band; automatic assignment is not safe."
                )
                return self._make_review(embedding, face_id, reason, ranked)
            return self._create_cluster(embedding, face_id)

    def assign_many(self, embeddings: Iterable[NormalizedFaceEmbedding],
                    face_ids: Iterable[str | None] | None = None) -> tuple[FaceAssignment, ...]:
        """Process embeddings sequentially in supplied order for deterministic updates."""
        items = tuple(embeddings)
        ids = tuple(face_ids) if face_ids is not None else (None,) * len(items)
        if len(ids) != len(items):
            raise ValueError("face_ids length must match embeddings length")
        # Validate all inputs before mutating state, avoiding partial batches on
        # malformed input. Duplicate IDs within a batch are also rejected.
        seen: set[str] = set()
        for embedding, face_id in zip(items, ids):
            self._validate_embedding(embedding)
            if face_id is not None:
                if not isinstance(face_id, str) or not face_id.strip():
                    raise ValueError("face_id must be a non-empty string or None")
                if face_id in seen:
                    raise DuplicateFaceError(f"Face '{face_id}' appears more than once in this batch")
                seen.add(face_id)
        # Hold the re-entrant lock for validation against existing IDs and the
        # complete sequence, so another thread cannot interleave assignments.
        with self._lock:
            for face_id in seen:
                if face_id in self._face_assignments:
                    raise DuplicateFaceError(f"Face '{face_id}' has already been processed")
            return tuple(self.assign(embedding, face_id) for embedding, face_id in zip(items, ids))

    def clear(self) -> None:
        """Reset all in-memory clusters, assignments, review items and counters."""
        with self._lock:
            self._clusters.clear()
            self._face_assignments.clear()
            self._review_queue.clear()
            self._total_faces_seen = self._assigned_faces = self._created_clusters = self._review_faces = 0
