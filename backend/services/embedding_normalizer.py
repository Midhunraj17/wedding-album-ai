from dataclasses import dataclass

import numpy as np

from backend.config import settings

from backend.services.recognizer import (
    FaceEmbedding,
    FaceEmbeddingBatch,
)


class EmbeddingNormalizationError(Exception):
    """Base exception for embedding normalization failures."""


@dataclass(frozen=True)
class NormalizedFaceEmbedding:

    vector: np.ndarray

    dimension: int

    model_name: str

    confidence: float

    source_bbox: tuple[float, float, float, float]

    original_norm: float

    normalized_norm: float

    @property
    def shape(self):
        return self.vector.shape


@dataclass(frozen=True)
class NormalizedEmbeddingBatch:

    embeddings: tuple[NormalizedFaceEmbedding, ...]

    count: int

    dimension: int

    model_name: str


class EmbeddingNormalizer:

    def __init__(
        self,
        embedding_dimension: int | None = None,
        epsilon: float = 1e-12,
    ):

        self.embedding_dimension = (
            embedding_dimension
            if embedding_dimension is not None
            else settings.arcface_embedding_dimension
        )

        self.epsilon = epsilon

        self._validate_configuration()

    def _validate_configuration(self):

        if (
            not isinstance(self.embedding_dimension, int)
            or isinstance(self.embedding_dimension, bool)
            or self.embedding_dimension <= 0
        ):
            raise ValueError(
                "Embedding dimension must be a positive integer."
            )

        if (
            not np.isfinite(self.epsilon)
            or self.epsilon <= 0
        ):
            raise ValueError(
                "Epsilon must be finite and greater than zero."
            )

    def _validate_embedding(
        self,
        embedding: FaceEmbedding,
    ) -> np.ndarray:

        if not isinstance(embedding, FaceEmbedding):
            raise TypeError(
                "Input must be a FaceEmbedding instance."
            )

        vector = embedding.vector

        if not isinstance(vector, np.ndarray):
            raise EmbeddingNormalizationError(
                "Embedding vector must be a NumPy array."
            )

        if vector.dtype != np.float32:
            raise EmbeddingNormalizationError(
                "Embedding vector must use float32."
            )

        if vector.ndim != 1:
            raise EmbeddingNormalizationError(
                "Embedding vector must be one-dimensional."
            )

        if vector.shape != (
            self.embedding_dimension,
        ):
            raise EmbeddingNormalizationError(
                f"Expected a {self.embedding_dimension}-dimensional "
                f"embedding, received {vector.shape}."
            )

        if embedding.dimension != self.embedding_dimension:
            raise EmbeddingNormalizationError(
                "Embedding metadata dimension does not match "
                "the configured dimension."
            )

        if not np.isfinite(vector).all():
            raise EmbeddingNormalizationError(
                "Embedding contains NaN or infinite values."
            )

        if not isinstance(embedding.model_name, str) or not embedding.model_name:
            raise EmbeddingNormalizationError(
                "Embedding model name must be a non-empty string."
            )

        if not np.isfinite(embedding.confidence):
            raise EmbeddingNormalizationError(
                "Embedding confidence must be finite."
            )

        if not 0.0 <= embedding.confidence <= 1.0:
            raise EmbeddingNormalizationError(
                "Embedding confidence must be between 0 and 1."
            )

        return vector

    def normalize(
        self,
        embedding: FaceEmbedding,
    ) -> NormalizedFaceEmbedding:

        vector = self._validate_embedding(
            embedding
        )

        # Calculate the original L2 norm.

        original_norm = float(
            np.linalg.norm(
                vector.astype(np.float64)
            )
        )

        if (
            not np.isfinite(original_norm)
            or original_norm <= self.epsilon
        ):
            raise EmbeddingNormalizationError(
                "Cannot normalize a zero-length or near-zero embedding."
            )

        # L2 normalization.

        normalized_vector = (
            vector.astype(np.float64) / original_norm
        )

        normalized_vector = np.ascontiguousarray(
            normalized_vector,
            dtype=np.float32,
        )

        # Validate the normalized vector.

        if not np.isfinite(normalized_vector).all():
            raise EmbeddingNormalizationError(
                "Normalization produced NaN or infinite values."
            )

        normalized_norm = float(
            np.linalg.norm(
                normalized_vector.astype(np.float64)
            )
        )

        if not np.isclose(
            normalized_norm,
            1.0,
            atol=1e-6,
        ):
            raise EmbeddingNormalizationError(
                f"Normalized embedding has unexpected norm: "
                f"{normalized_norm}."
            )

        return NormalizedFaceEmbedding(
            vector=normalized_vector,
            dimension=self.embedding_dimension,
            model_name=embedding.model_name,
            confidence=embedding.confidence,
            source_bbox=embedding.source_bbox,
            original_norm=original_norm,
            normalized_norm=normalized_norm,
        )

    def normalize_many(
        self,
        embeddings: (
            FaceEmbeddingBatch
            | tuple[FaceEmbedding, ...]
            | list[FaceEmbedding]
        ),
    ) -> NormalizedEmbeddingBatch:

        if isinstance(embeddings, FaceEmbeddingBatch):

            embedding_items = embeddings.embeddings

            if embeddings.count != len(embedding_items):
                raise EmbeddingNormalizationError(
                    "Batch count does not match the number of embeddings."
                )

            if embeddings.dimension != self.embedding_dimension:
                raise EmbeddingNormalizationError(
                    "Batch embedding dimension does not match "
                    "the configured dimension."
                )

            if not embedding_items:
                raise EmbeddingNormalizationError(
                    "Cannot normalize an empty embedding batch."
                )

            model_name = embeddings.model_name

        elif isinstance(embeddings, (tuple, list)):

            embedding_items = tuple(embeddings)

            if not embedding_items:
                raise EmbeddingNormalizationError(
                    "Cannot normalize an empty embedding batch."
                )

            model_name = embedding_items[0].model_name

        else:

            raise TypeError(
                "Input must be a FaceEmbeddingBatch, tuple, or list."
            )

        normalized_embeddings = []

        for embedding in embedding_items:

            if embedding.model_name != model_name:
                raise EmbeddingNormalizationError(
                    "All embeddings in a batch must use the same model."
                )

            normalized_embeddings.append(
                self.normalize(embedding)
            )

        return NormalizedEmbeddingBatch(
            embeddings=tuple(normalized_embeddings),
            count=len(normalized_embeddings),
            dimension=self.embedding_dimension,
            model_name=model_name,
        )