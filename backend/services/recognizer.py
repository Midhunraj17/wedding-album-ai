from dataclasses import dataclass

import numpy as np

from backend.config import settings

from backend.services.face_aligner import AlignedFace

from backend.services.arcface_preprocessor import (
    ArcFacePreprocessor,
    PreprocessedFace,
    PreprocessedFaceBatch,
)

from backend.services.arcface_runtime import (
    ArcFaceRuntime,
    ArcFaceRuntimeError,
)


class FaceRecognitionError(Exception):
    """Base exception for face recognition failures."""


@dataclass(frozen=True)
class FaceEmbedding:

    vector: np.ndarray

    dimension: int

    model_name: str

    confidence: float

    source_bbox: tuple[float, float, float, float]

    @property
    def shape(self):
        return self.vector.shape


@dataclass(frozen=True)
class FaceEmbeddingBatch:

    embeddings: tuple[FaceEmbedding, ...]

    count: int

    dimension: int

    model_name: str


class FaceRecognizer:

    def __init__(
        self,
        runtime: ArcFaceRuntime | None = None,
        preprocessor: ArcFacePreprocessor | None = None,
    ):

        self.runtime = runtime or ArcFaceRuntime()

        self.preprocessor = (
            preprocessor or ArcFacePreprocessor()
        )

        self.embedding_dimension = (
            settings.arcface_embedding_dimension
        )

        self.model_name = settings.arcface_model_name

        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    def load(self):

        try:

            metadata = self.runtime.load()

        except Exception as exc:

            raise FaceRecognitionError(
                f"Unable to load ArcFace model: {exc}"
            ) from exc

        if metadata is None:
            raise FaceRecognitionError(
                "ArcFace runtime returned no model metadata."
            )

        if (
            isinstance(metadata.output_shape[1], int)
            and metadata.output_shape[1] != self.embedding_dimension
        ):
            raise FaceRecognitionError(
                "ArcFace model embedding dimension does not match "
                "the configured embedding dimension."
            )

        self._is_loaded = True

        return metadata

    def _validate_output(
        self,
        output: np.ndarray,
        expected_count: int,
    ) -> np.ndarray:

        if not isinstance(output, np.ndarray):
            raise FaceRecognitionError(
                "ArcFace output must be a NumPy array."
            )

        if output.dtype != np.float32:
            raise FaceRecognitionError(
                "ArcFace output must use float32."
            )

        expected_shape = (
            expected_count,
            self.embedding_dimension,
        )

        if output.shape != expected_shape:
            raise FaceRecognitionError(
                f"Unexpected embedding output shape: {output.shape}. "
                f"Expected {expected_shape}."
            )

        if not np.isfinite(output).all():
            raise FaceRecognitionError(
                "Embedding output contains NaN or infinite values."
            )

        if np.any(np.linalg.norm(output, axis=1) <= 1e-12):
            raise FaceRecognitionError(
                "ArcFace produced a zero-length embedding."
            )

        return np.ascontiguousarray(
            output,
            dtype=np.float32,
        )

    def _run_inference(
        self,
        preprocessed: PreprocessedFace | PreprocessedFaceBatch,
    ) -> np.ndarray:

        if not self.is_loaded:
            raise FaceRecognitionError(
                "Face recognizer is not loaded. Call load() first."
            )

        try:

            outputs = self.runtime.run(
                preprocessed.tensor
            )

        except Exception as exc:

            raise FaceRecognitionError(
                f"ArcFace inference failed: {exc}"
            ) from exc

        if not isinstance(outputs, (list, tuple)):
            raise FaceRecognitionError(
                "Runtime must return a list or tuple of outputs."
            )

        if len(outputs) != 1:
            raise FaceRecognitionError(
                "Expected exactly one ArcFace output."
            )

        output = outputs[0]

        return self._validate_output(
            output,
            expected_count=preprocessed.tensor.shape[0],
        )

    def extract(
        self,
        aligned_face: AlignedFace,
    ) -> FaceEmbedding:

        if not isinstance(aligned_face, AlignedFace):
            raise TypeError(
                "Input must be an AlignedFace instance."
            )

        try:

            preprocessed = self.preprocessor.preprocess(
                aligned_face
            )

            embeddings = self._run_inference(
                preprocessed
            )

        except Exception as exc:

            if isinstance(exc, FaceRecognitionError):
                raise

            raise FaceRecognitionError(
                f"Face embedding extraction failed: {exc}"
            ) from exc

        vector = embeddings[0].copy()

        return FaceEmbedding(
            vector=vector,
            dimension=self.embedding_dimension,
            model_name=self.model_name,
            confidence=aligned_face.confidence,
            source_bbox=aligned_face.source_bbox,
        )

    def extract_many(
        self,
        aligned_faces: tuple[AlignedFace, ...] | list[AlignedFace],
    ) -> FaceEmbeddingBatch:

        if not isinstance(aligned_faces, (tuple, list)):
            raise TypeError(
                "Aligned faces must be a tuple or list."
            )

        if not aligned_faces:
            raise FaceRecognitionError(
                "Cannot extract embeddings from an empty collection."
            )

        for face in aligned_faces:

            if not isinstance(face, AlignedFace):
                raise TypeError(
                    "Every input must be an AlignedFace instance."
                )

        try:

            preprocessed = self.preprocessor.preprocess_many(
                aligned_faces
            )

            embeddings = self._run_inference(
                preprocessed
            )

        except Exception as exc:

            if isinstance(exc, FaceRecognitionError):
                raise

            raise FaceRecognitionError(
                f"Batch embedding extraction failed: {exc}"
            ) from exc

        results = []

        for index, face in enumerate(aligned_faces):

            results.append(
                FaceEmbedding(
                    vector=embeddings[index].copy(),
                    dimension=self.embedding_dimension,
                    model_name=self.model_name,
                    confidence=face.confidence,
                    source_bbox=face.source_bbox,
                )
            )

        return FaceEmbeddingBatch(
            embeddings=tuple(results),
            count=len(results),
            dimension=self.embedding_dimension,
            model_name=self.model_name,
        )