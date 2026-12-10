import math
import time

from dataclasses import asdict, dataclass
from typing import Sequence

from backend.services.detector import ScrfdDetector
from backend.services.image_loader import LoadedImage


@dataclass(frozen=True)
class ImageBenchmarkResult:

    source_name: str

    width: int
    height: int

    processing_time_ms: float

    face_count: int

    success: bool

    error: str | None = None


@dataclass(frozen=True)
class BenchmarkSummary:

    total_images: int

    successful_images: int

    failed_images: int

    total_faces: int

    total_processing_time_ms: float

    average_latency_ms: float

    median_latency_ms: float

    minimum_latency_ms: float

    maximum_latency_ms: float

    p95_latency_ms: float

    images_per_second: float

    faces_per_second: float


@dataclass(frozen=True)
class BenchmarkReport:

    warmup_runs: int

    image_results: tuple[ImageBenchmarkResult, ...]

    summary: BenchmarkSummary

    def to_dict(self) -> dict:

        return {
            "warmup_runs": self.warmup_runs,
            "summary": asdict(self.summary),
            "images": [
                asdict(result)
                for result in self.image_results
            ],
        }


class PipelineBenchmark:

    def __init__(
        self,
        detector: ScrfdDetector,
    ):

        if not isinstance(detector, ScrfdDetector):
            raise TypeError(
                "Detector must be a ScrfdDetector instance."
            )

        self.detector = detector

    @staticmethod
    def _calculate_percentile(
        values: list[float],
        percentile: float,
    ) -> float:

        if not values:
            return 0.0

        return float(
            __import__("numpy").percentile(
                values,
                percentile,
            )
        )

    @staticmethod
    def _validate_images(
        images: Sequence[LoadedImage],
    ) -> None:

        if not isinstance(images, (list, tuple)):
            raise TypeError(
                "Images must be provided as a list or tuple."
            )

        for image in images:

            if not isinstance(image, LoadedImage):
                raise TypeError(
                    "Every item must be a LoadedImage instance."
                )

    def run(
        self,
        images: Sequence[LoadedImage],
        warmup_runs: int = 1,
    ) -> BenchmarkReport:

        self._validate_images(images)

        if (
            not isinstance(warmup_runs, int)
            or isinstance(warmup_runs, bool)
            or warmup_runs < 0
        ):
            raise ValueError(
                "Warmup runs must be a non-negative integer."
            )

        if not self.detector.runtime.is_loaded:
            raise RuntimeError(
                "Detector model must be loaded before benchmarking."
            )

        if not images:
            raise ValueError(
                "At least one image is required for benchmarking."
            )

        warmup_count = min(
            warmup_runs,
            len(images),
        )

        # Warmup runs are excluded from measured results.
        for index in range(warmup_count):

            self.detector.detect(
                images[index]
            )

        measured_images = images[warmup_count:]

        if not measured_images:
            raise ValueError(
                "No images remain after warmup runs."
            )

        image_results = []

        for image in measured_images:

            start_time = time.perf_counter()

            try:

                detection_result = self.detector.detect(
                    image
                )

                elapsed_ms = (
                    time.perf_counter() - start_time
                ) * 1000.0

                image_results.append(
                    ImageBenchmarkResult(
                        source_name=image.source_name,
                        width=image.width,
                        height=image.height,
                        processing_time_ms=round(
                            elapsed_ms,
                            4,
                        ),
                        face_count=detection_result.face_count,
                        success=True,
                    )
                )

            except Exception as exc:

                elapsed_ms = (
                    time.perf_counter() - start_time
                ) * 1000.0

                image_results.append(
                    ImageBenchmarkResult(
                        source_name=image.source_name,
                        width=image.width,
                        height=image.height,
                        processing_time_ms=round(
                            elapsed_ms,
                            4,
                        ),
                        face_count=0,
                        success=False,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )

        successful_results = [
            result
            for result in image_results
            if result.success
        ]

        latencies = [
            result.processing_time_ms
            for result in successful_results
        ]

        total_time_ms = sum(latencies)

        successful_count = len(successful_results)

        failed_count = (
            len(image_results) - successful_count
        )

        total_faces = sum(
            result.face_count
            for result in successful_results
        )

        average_latency = (
            total_time_ms / successful_count
            if successful_count
            else 0.0
        )

        median_latency = (
            self._calculate_percentile(
                latencies,
                50,
            )
            if latencies
            else 0.0
        )

        minimum_latency = (
            min(latencies)
            if latencies
            else 0.0
        )

        maximum_latency = (
            max(latencies)
            if latencies
            else 0.0
        )

        p95_latency = (
            self._calculate_percentile(
                latencies,
                95,
            )
            if latencies
            else 0.0
        )

        images_per_second = (
            successful_count / (total_time_ms / 1000.0)
            if total_time_ms > 0
            else 0.0
        )

        faces_per_second = (
            total_faces / (total_time_ms / 1000.0)
            if total_time_ms > 0
            else 0.0
        )

        summary = BenchmarkSummary(
            total_images=len(image_results),
            successful_images=successful_count,
            failed_images=failed_count,
            total_faces=total_faces,
            total_processing_time_ms=round(
                total_time_ms,
                4,
            ),
            average_latency_ms=round(
                average_latency,
                4,
            ),
            median_latency_ms=round(
                median_latency,
                4,
            ),
            minimum_latency_ms=round(
                minimum_latency,
                4,
            ),
            maximum_latency_ms=round(
                maximum_latency,
                4,
            ),
            p95_latency_ms=round(
                p95_latency,
                4,
            ),
            images_per_second=round(
                images_per_second,
                4,
            ),
            faces_per_second=round(
                faces_per_second,
                4,
            ),
        )

        return BenchmarkReport(
            warmup_runs=warmup_count,
            image_results=tuple(image_results),
            summary=summary,
        )