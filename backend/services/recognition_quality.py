from dataclasses import dataclass
from enum import Enum

import numpy as np

from backend.config import settings

from backend.services.recognizer import (
    FaceEmbedding,
    FaceEmbeddingBatch,
)

from backend.services.embedding_normalizer import (
    NormalizedFaceEmbedding,
    NormalizedEmbeddingBatch,
)


class RecognitionQualityError(Exception):
    """Base exception for recognition quality failures."""


class RecognitionQualityStatus(str, Enum):

    ACCEPT = "accept"
    REVIEW = "review"
    REJECT = "reject"


@dataclass(frozen=True)
class RecognitionQualityConfig:

    embedding_dimension: int = 512

    minimum_confidence: float = 0.30

    recommended_confidence: float = 0.60

    minimum_embedding_norm: float = 1e-12

    normalized_norm_tolerance: float = 1e-4

    def __post_init__(self):

        if (
            not isinstance(self.embedding_dimension, int)
            or isinstance(self.embedding_dimension, bool)
            or self.embedding_dimension <= 0
        ):
            raise ValueError(
                "Embedding dimension must be a positive integer."
            )

        if not (
            np.isfinite(self.minimum_confidence)
            and 0.0 <= self.minimum_confidence <= 1.0
        ):
            raise ValueError(
                "Minimum confidence must be between 0 and 1."
            )

        if not (
            np.isfinite(self.recommended_confidence)
            and 0.0 <= self.recommended_confidence <= 1.0
        ):
            raise ValueError(
                "Recommended confidence must be between 0 and 1."
            )

        if self.recommended_confidence < self.minimum_confidence:
            raise ValueError(
                "Recommended confidence cannot be lower "
                "than minimum confidence."
            )

        if (
            not np.isfinite(self.minimum_embedding_norm)
            or self.minimum_embedding_norm <= 0
        ):
            raise ValueError(
                "Minimum embedding norm must be positive."
            )

        if (
            not np.isfinite(self.normalized_norm_tolerance)
            or self.normalized_norm_tolerance <= 0
        ):
            raise ValueError(
                "Normalized norm tolerance must be positive."
            )


@dataclass(frozen=True)
class RecognitionQualityResult:

    status: RecognitionQualityStatus

    quality_score: float

    confidence: float

    embedding_dimension: int

    embedding_norm: float

    model_name: str

    is_normalized: bool

    issues: tuple[str, ...]

    @property
    def is_acceptable(self) -> bool:

        return self.status == RecognitionQualityStatus.ACCEPT

    @property
    def requires_review(self) -> bool:

        return self.status == RecognitionQualityStatus.REVIEW

    @property
    def is_rejected(self) -> bool:

        return self.status == RecognitionQualityStatus.REJECT


@dataclass(frozen=True)
class RecognitionQualityBatch:

    results: tuple[RecognitionQualityResult, ...]

    count: int

    accepted_count: int

    review_count: int

    rejected_count: int

    @property
    def all_acceptable(self) -> bool:

        return self.accepted_count == self.count


class RecognitionQualityAssessor:

    def __init__(
        self,
        config: RecognitionQualityConfig | None = None,
    ):

        self.config = config or RecognitionQualityConfig(
            embedding_dimension=settings.arcface_embedding_dimension
        )

    @staticmethod
    def _validate_bbox(
        bbox,
    ) -> bool:

        try:

            coordinates = np.asarray(
                bbox,
                dtype=np.float64,
            )

        except (TypeError, ValueError):

            return False

        if coordinates.shape != (4,):
            return False

        if not np.isfinite(coordinates).all():
            return False

        x1, y1, x2, y2 = coordinates

        return bool(
            x2 > x1 and y2 > y1
        )

    def _validate_embedding(
        self,
        embedding,
    ):

        if not isinstance(
            embedding,
            (
                FaceEmbedding,
                NormalizedFaceEmbedding,
            ),
        ):
            raise TypeError(
                "Input must be a FaceEmbedding or "
                "NormalizedFaceEmbedding instance."
            )

        vector = embedding.vector

        if not isinstance(vector, np.ndarray):
            raise RecognitionQualityError(
                "Embedding vector must be a NumPy array."
            )

        if vector.dtype != np.float32:
            raise RecognitionQualityError(
                "Embedding vector must use float32."
            )

        if vector.ndim != 1:
            raise RecognitionQualityError(
                "Embedding vector must be one-dimensional."
            )

        expected_dimension = self.config.embedding_dimension

        if vector.shape != (expected_dimension,):
            raise RecognitionQualityError(
                f"Expected {expected_dimension}-dimensional "
                f"embedding, received {vector.shape}."
            )

        if embedding.dimension != expected_dimension:
            raise RecognitionQualityError(
                "Embedding metadata dimension does not match "
                "the configured dimension."
            )

        if not np.isfinite(vector).all():
            raise RecognitionQualityError(
                "Embedding contains NaN or infinite values."
            )

        if (
            not isinstance(embedding.model_name, str)
            or not embedding.model_name.strip()
        ):
            raise RecognitionQualityError(
                "Embedding model name must be non-empty."
            )

        if (
            not np.isfinite(embedding.confidence)
            or not 0.0 <= embedding.confidence <= 1.0
        ):
            raise RecognitionQualityError(
                "Embedding confidence must be between 0 and 1."
            )

        if not self._validate_bbox(embedding.source_bbox):
            raise RecognitionQualityError(
                "Embedding contains invalid source bounding-box metadata."
            )

        norm = float(
            np.linalg.norm(
                vector.astype(np.float64)
            )
        )

        if (
            not np.isfinite(norm)
            or norm <= self.config.minimum_embedding_norm
        ):
            raise RecognitionQualityError(
                "Embedding has a zero-length or near-zero norm."
            )

        is_normalized = isinstance(
            embedding,
            NormalizedFaceEmbedding,
        )

        if is_normalized:

            if not np.isfinite(embedding.original_norm):
                raise RecognitionQualityError(
                    "Original embedding norm is invalid."
                )

            if (
                embedding.original_norm
                <= self.config.minimum_embedding_norm
            ):
                raise RecognitionQualityError(
                    "Original embedding norm is too small."
                )

            if not np.isfinite(embedding.normalized_norm):
                raise RecognitionQualityError(
                    "Normalized norm metadata is invalid."
                )

            if not np.isclose(
                norm,
                1.0,
                atol=self.config.normalized_norm_tolerance,
            ):
                raise RecognitionQualityError(
                    "Normalized embedding does not have unit L2 norm."
                )

            if not np.isclose(
                embedding.normalized_norm,
                norm,
                atol=self.config.normalized_norm_tolerance,
            ):
                raise RecognitionQualityError(
                    "Normalized norm metadata does not match "
                    "the actual embedding norm."
                )

        return norm, is_normalized

    def assess(
        self,
        embedding: FaceEmbedding | NormalizedFaceEmbedding,
    ) -> RecognitionQualityResult:

        norm, is_normalized = self._validate_embedding(
            embedding
        )

        confidence = float(
            embedding.confidence
        )

        issues = []

        if confidence < self.config.minimum_confidence:

            status = RecognitionQualityStatus.REJECT

            issues.append(
                "low_embedding_detection_confidence"
            )

        elif confidence < self.config.recommended_confidence:

            status = RecognitionQualityStatus.REVIEW

            issues.append(
                "moderate_embedding_detection_confidence"
            )

        else:

            status = RecognitionQualityStatus.ACCEPT

        # This score represents technical QC based on the
        # detection confidence carried with the embedding.
        # It is NOT an identity-match probability.

        quality_score = round(
            confidence * 100.0,
            2,
        )

        return RecognitionQualityResult(
            status=status,
            quality_score=quality_score,
            confidence=confidence,
            embedding_dimension=embedding.dimension,
            embedding_norm=norm,
            model_name=embedding.model_name,
            is_normalized=is_normalized,
            issues=tuple(issues),
        )

    def assess_many(
        self,
        embeddings: (
            FaceEmbeddingBatch
            | NormalizedEmbeddingBatch
            | tuple
            | list
        ),
    ) -> RecognitionQualityBatch:

        if isinstance(
            embeddings,
            (
                FaceEmbeddingBatch,
                NormalizedEmbeddingBatch,
            ),
        ):

            items = embeddings.embeddings

            if embeddings.count != len(items):
                raise RecognitionQualityError(
                    "Batch count does not match the number "
                    "of embeddings."
                )

            if embeddings.dimension != self.config.embedding_dimension:
                raise RecognitionQualityError(
                    "Batch embedding dimension does not match "
                    "the configured dimension."
                )

            if not items:
                raise RecognitionQualityError(
                    "Cannot assess an empty embedding batch."
                )

            expected_model = embeddings.model_name

        elif isinstance(embeddings, (tuple, list)):

            items = tuple(embeddings)

            if not items:
                raise RecognitionQualityError(
                    "Cannot assess an empty embedding batch."
                )

            expected_model = None

        else:

            raise TypeError(
                "Input must be an embedding batch, tuple, or list."
            )

        results = []

        for embedding in items:

            result = self.assess(
                embedding
            )

            if expected_model is None:
                expected_model = result.model_name

            if result.model_name != expected_model:
                raise RecognitionQualityError(
                    "Embedding batch contains inconsistent model names."
                )

            results.append(result)

        results = tuple(results)

        accepted_count = sum(
            result.status == RecognitionQualityStatus.ACCEPT
            for result in results
        )

        review_count = sum(
            result.status == RecognitionQualityStatus.REVIEW
            for result in results
        )

        rejected_count = sum(
            result.status == RecognitionQualityStatus.REJECT
            for result in results
        )

        return RecognitionQualityBatch(
            results=results,
            count=len(results),
            accepted_count=accepted_count,
            review_count=review_count,
            rejected_count=rejected_count,
        )