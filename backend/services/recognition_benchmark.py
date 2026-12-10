import time

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from backend.services.face_aligner import AlignedFace

from backend.services.recognizer import (
    FaceRecognizer,
    FaceEmbedding,
    FaceEmbeddingBatch,
)

from backend.services.embedding_normalizer import (
    EmbeddingNormalizer,
)


class RecognitionBenchmarkError(Exception):
    """Base exception for recognition benchmark failures."""


@dataclass(frozen=True)
class LatencyStatistics:

    samples: int

    average_ms: float

    median_ms: float

    minimum_ms: float

    maximum_ms: float

    p50_ms: float

    p95_ms: float


@dataclass(frozen=True)
class BatchBenchmarkResult:

    batch_size: int

    batch_count: int

    faces_processed: int

    total_time_ms: float

    average_batch_latency_ms: float

    median_batch_latency_ms: float

    p95_batch_latency_ms: float

    faces_per_second: float


@dataclass(frozen=True)
class RecognitionStageTimings:

    sample_faces: int

    preprocessing: LatencyStatistics

    inference: LatencyStatistics

    normalization: LatencyStatistics

    end_to_end: LatencyStatistics


@dataclass(frozen=True)
class RecognitionBenchmarkReport:

    model_path: str

    model_providers: tuple[str, ...]

    cpu_threads: int

    model_load_time_ms: float

    model_was_already_loaded: bool

    total_available_faces: int

    benchmarked_faces: int

    warmup_runs: int

    repeats: int

    single_face_latency: LatencyStatistics

    batch_results: tuple[BatchBenchmarkResult, ...]

    stage_timings: RecognitionStageTimings

    def to_dict(self) -> dict:

        return asdict(self)


class RecognitionBenchmark:

    def __init__(
        self,
        recognizer: FaceRecognizer,
        normalizer: EmbeddingNormalizer | None = None,
    ):

        if not isinstance(recognizer, FaceRecognizer):
            raise TypeError(
                "Recognizer must be a FaceRecognizer instance."
            )

        self.recognizer = recognizer

        self.normalizer = (
            normalizer or EmbeddingNormalizer()
        )

    @staticmethod
    def _validate_faces(
        faces: Sequence[AlignedFace],
    ) -> None:

        if not isinstance(faces, (list, tuple)):
            raise TypeError(
                "Faces must be provided as a list or tuple."
            )

        if not faces:
            raise ValueError(
                "At least one aligned face is required."
            )

        for face in faces:

            if not isinstance(face, AlignedFace):
                raise TypeError(
                    "Every item must be an AlignedFace instance."
                )

    @staticmethod
    def _validate_configuration(
        warmup_runs: int,
        repeats: int,
        batch_sizes: tuple[int, ...],
        sample_limit: int,
    ) -> None:

        if (
            not isinstance(warmup_runs, int)
            or isinstance(warmup_runs, bool)
            or warmup_runs < 0
        ):
            raise ValueError(
                "Warmup runs must be a non-negative integer."
            )

        if (
            not isinstance(repeats, int)
            or isinstance(repeats, bool)
            or repeats <= 0
        ):
            raise ValueError(
                "Repeats must be a positive integer."
            )

        if not isinstance(batch_sizes, (list, tuple)):
            raise TypeError(
                "Batch sizes must be a list or tuple."
            )

        if not batch_sizes:
            raise ValueError(
                "At least one batch size is required."
            )

        for batch_size in batch_sizes:

            if (
                not isinstance(batch_size, int)
                or isinstance(batch_size, bool)
                or batch_size <= 0
            ):
                raise ValueError(
                    "Every batch size must be a positive integer."
                )

        if (
            not isinstance(sample_limit, int)
            or isinstance(sample_limit, bool)
            or sample_limit <= 0
        ):
            raise ValueError(
                "Sample limit must be a positive integer."
            )

    @staticmethod
    def _statistics(
        values: list[float],
    ) -> LatencyStatistics:

        if not values:
            raise ValueError(
                "Cannot calculate statistics from empty samples."
            )

        array = np.asarray(
            values,
            dtype=np.float64,
        )

        return LatencyStatistics(
            samples=len(values),
            average_ms=round(
                float(np.mean(array)),
                4,
            ),
            median_ms=round(
                float(np.median(array)),
                4,
            ),
            minimum_ms=round(
                float(np.min(array)),
                4,
            ),
            maximum_ms=round(
                float(np.max(array)),
                4,
            ),
            p50_ms=round(
                float(np.percentile(array, 50)),
                4,
            ),
            p95_ms=round(
                float(np.percentile(array, 95)),
                4,
            ),
        )

    def _load_model(self):

        if self.recognizer.is_loaded:

            metadata = self.recognizer.runtime.load()

            return metadata, 0.0, True

        start = time.perf_counter()

        metadata = self.recognizer.load()

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000.0

        return metadata, elapsed_ms, False

    def _benchmark_single_face(
        self,
        faces: tuple[AlignedFace, ...],
        repeats: int,
    ) -> LatencyStatistics:

        latencies = []

        for _ in range(repeats):

            for face in faces:

                start = time.perf_counter()

                self.recognizer.extract(face)

                elapsed_ms = (
                    time.perf_counter() - start
                ) * 1000.0

                latencies.append(elapsed_ms)

        return self._statistics(latencies)

    def _benchmark_batches(
        self,
        faces: tuple[AlignedFace, ...],
        batch_sizes: tuple[int, ...],
        repeats: int,
    ) -> tuple[BatchBenchmarkResult, ...]:

        results = []

        for batch_size in sorted(set(batch_sizes)):

            latencies = []

            processed_faces = 0

            total_time_ms = 0.0

            batches = [
                faces[index:index + batch_size]
                for index in range(
                    0,
                    len(faces),
                    batch_size,
                )
            ]

            for _ in range(repeats):

                for batch in batches:

                    start = time.perf_counter()

                    self.recognizer.extract_many(batch)

                    elapsed_ms = (
                        time.perf_counter() - start
                    ) * 1000.0

                    latencies.append(elapsed_ms)

                    total_time_ms += elapsed_ms

                    processed_faces += len(batch)

            total_seconds = total_time_ms / 1000.0

            throughput = (
                processed_faces / total_seconds
                if total_seconds > 0
                else 0.0
            )

            results.append(
                BatchBenchmarkResult(
                    batch_size=batch_size,
                    batch_count=len(batches) * repeats,
                    faces_processed=processed_faces,
                    total_time_ms=round(
                        total_time_ms,
                        4,
                    ),
                    average_batch_latency_ms=round(
                        float(np.mean(latencies)),
                        4,
                    ),
                    median_batch_latency_ms=round(
                        float(np.median(latencies)),
                        4,
                    ),
                    p95_batch_latency_ms=round(
                        float(np.percentile(latencies, 95)),
                        4,
                    ),
                    faces_per_second=round(
                        throughput,
                        4,
                    ),
                )
            )

        return tuple(results)

    def _benchmark_stages(
        self,
        faces: tuple[AlignedFace, ...],
        repeats: int,
    ) -> RecognitionStageTimings:

        preprocessing_times = []

        inference_times = []

        normalization_times = []

        end_to_end_times = []

        for _ in range(repeats):

            # ---------------------------------
            # 1. Preprocessing
            # ---------------------------------

            start = time.perf_counter()

            preprocessed = (
                self.recognizer.preprocessor.preprocess_many(
                    faces
                )
            )

            preprocessing_times.append(
                (
                    time.perf_counter() - start
                ) * 1000.0
            )

            # ---------------------------------
            # 2. ONNX inference
            # ---------------------------------

            start = time.perf_counter()

            outputs = self.recognizer.runtime.run(
                preprocessed.tensor
            )

            if not isinstance(outputs, (list, tuple)):
                raise RecognitionBenchmarkError(
                    "Runtime returned an invalid output collection."
                )

            if len(outputs) != 1:
                raise RecognitionBenchmarkError(
                    "Expected exactly one ArcFace output."
                )

            embeddings = self.recognizer._validate_output(
                outputs[0],
                expected_count=len(faces),
            )

            inference_times.append(
                (
                    time.perf_counter() - start
                ) * 1000.0
            )

            # ---------------------------------
            # 3. Embedding normalization
            # ---------------------------------

            embedding_items = tuple(
                FaceEmbedding(
                    vector=embeddings[index].copy(),
                    dimension=self.recognizer.embedding_dimension,
                    model_name=self.recognizer.model_name,
                    confidence=face.confidence,
                    source_bbox=face.source_bbox,
                )
                for index, face in enumerate(faces)
            )

            embedding_batch = FaceEmbeddingBatch(
                embeddings=embedding_items,
                count=len(embedding_items),
                dimension=self.recognizer.embedding_dimension,
                model_name=self.recognizer.model_name,
            )

            start = time.perf_counter()

            self.normalizer.normalize_many(
                embedding_batch
            )

            normalization_times.append(
                (
                    time.perf_counter() - start
                ) * 1000.0
            )

            # ---------------------------------
            # 4. Complete recognition pipeline
            # ---------------------------------

            start = time.perf_counter()

            raw_embeddings = self.recognizer.extract_many(
                faces
            )

            self.normalizer.normalize_many(
                raw_embeddings
            )

            end_to_end_times.append(
                (
                    time.perf_counter() - start
                ) * 1000.0
            )

        return RecognitionStageTimings(
            sample_faces=len(faces),
            preprocessing=self._statistics(
                preprocessing_times
            ),
            inference=self._statistics(
                inference_times
            ),
            normalization=self._statistics(
                normalization_times
            ),
            end_to_end=self._statistics(
                end_to_end_times
            ),
        )

    def run(
        self,
        faces: Sequence[AlignedFace],
        warmup_runs: int = 2,
        repeats: int = 5,
        batch_sizes: tuple[int, ...] = (1, 2, 4, 8),
        sample_limit: int = 128,
    ) -> RecognitionBenchmarkReport:

        self._validate_faces(faces)

        self._validate_configuration(
            warmup_runs=warmup_runs,
            repeats=repeats,
            batch_sizes=batch_sizes,
            sample_limit=sample_limit,
        )

        # ---------------------------------
        # Model loading
        # ---------------------------------

        metadata, load_time_ms, was_loaded = (
            self._load_model()
        )

        # ---------------------------------
        # Select benchmark samples
        # ---------------------------------

        sampled_faces = tuple(
            faces[:sample_limit]
        )

        # ---------------------------------
        # Warmup
        # ---------------------------------

        actual_warmup_runs = min(
            warmup_runs,
            len(sampled_faces),
        )

        if actual_warmup_runs > 0:

            warmup_faces = sampled_faces[
                :actual_warmup_runs
            ]

            warmup_embeddings = (
                self.recognizer.extract_many(
                    warmup_faces
                )
            )

            self.normalizer.normalize_many(
                warmup_embeddings
            )

        # ---------------------------------
        # Single-face benchmarking
        # ---------------------------------

        single_face_statistics = (
            self._benchmark_single_face(
                faces=sampled_faces,
                repeats=repeats,
            )
        )

        # ---------------------------------
        # Batch benchmarking
        # ---------------------------------

        batch_results = self._benchmark_batches(
            faces=sampled_faces,
            batch_sizes=batch_sizes,
            repeats=repeats,
        )

        # ---------------------------------
        # Stage benchmarking
        # ---------------------------------

        stage_sample_count = min(
            len(sampled_faces),
            max(1, min(batch_sizes)),
        )

        stage_timings = self._benchmark_stages(
            faces=sampled_faces[:stage_sample_count],
            repeats=repeats,
        )

        # ---------------------------------
        # Model metadata
        # ---------------------------------

        model_path = str(
            getattr(
                metadata,
                "model_path",
                self.recognizer.runtime.__class__.__name__,
            )
        )

        providers = tuple(
            getattr(
                metadata,
                "providers",
                (),
            )
        )

        cpu_threads = int(
            getattr(
                self.recognizer.runtime,
                "cpu_threads",
                0,
            )
        )

        return RecognitionBenchmarkReport(
            model_path=model_path,
            model_providers=providers,
            cpu_threads=cpu_threads,
            model_load_time_ms=round(
                load_time_ms,
                4,
            ),
            model_was_already_loaded=was_loaded,
            total_available_faces=len(faces),
            benchmarked_faces=len(sampled_faces),
            warmup_runs=actual_warmup_runs,
            repeats=repeats,
            single_face_latency=single_face_statistics,
            batch_results=batch_results,
            stage_timings=stage_timings,
        )