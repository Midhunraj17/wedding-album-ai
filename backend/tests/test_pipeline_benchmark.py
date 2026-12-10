from types import SimpleNamespace

import pytest

from backend.services.detector import ScrfdDetector

from backend.services.image_loader import LoadedImage

from backend.services.pipeline_benchmark import (
    BenchmarkReport,
    PipelineBenchmark,
)


class FakeRuntime:

    def __init__(self):

        self.is_loaded = True


class FakeDetector:

    def __init__(
        self,
        face_counts=None,
        failing_images=None,
    ):

        self.runtime = FakeRuntime()

        self.face_counts = face_counts or {}

        self.failing_images = failing_images or []

        self.call_count = 0

    def detect(self, image):

        self.call_count += 1

        if image.source_name in self.failing_images:

            raise RuntimeError(
                "Synthetic detection failure."
            )

        face_count = self.face_counts.get(
            image.source_name,
            1,
        )

        return SimpleNamespace(
            face_count=face_count
        )


def create_image(
    name="test.jpg",
):

    return LoadedImage(
        image=None,
        width=640,
        height=480,
        format="JPEG",
        source_name=name,
    )


def create_benchmark(
    face_counts=None,
    failing_images=None,
):

    # Bypass the concrete detector type check for isolated tests.
    detector = object.__new__(ScrfdDetector)

    detector.runtime = FakeRuntime()

    fake_detector = FakeDetector(
        face_counts=face_counts,
        failing_images=failing_images,
    )

    detector.detect = fake_detector.detect

    return PipelineBenchmark(detector), fake_detector


def test_benchmark_returns_report():

    benchmark, _ = create_benchmark()

    report = benchmark.run(
        [
            create_image("one.jpg"),
            create_image("two.jpg"),
        ],
        warmup_runs=0,
    )

    assert isinstance(
        report,
        BenchmarkReport,
    )


def test_benchmark_counts_images():

    benchmark, _ = create_benchmark()

    report = benchmark.run(
        [
            create_image("one.jpg"),
            create_image("two.jpg"),
            create_image("three.jpg"),
        ],
        warmup_runs=0,
    )

    assert report.summary.total_images == 3

    assert report.summary.successful_images == 3

    assert report.summary.failed_images == 0


def test_benchmark_counts_detected_faces():

    benchmark, _ = create_benchmark(
        face_counts={
            "one.jpg": 2,
            "two.jpg": 4,
            "three.jpg": 1,
        }
    )

    report = benchmark.run(
        [
            create_image("one.jpg"),
            create_image("two.jpg"),
            create_image("three.jpg"),
        ],
        warmup_runs=0,
    )

    assert report.summary.total_faces == 7


def test_benchmark_excludes_warmup_runs():

    benchmark, fake_detector = create_benchmark()

    images = [
        create_image("one.jpg"),
        create_image("two.jpg"),
        create_image("three.jpg"),
    ]

    report = benchmark.run(
        images,
        warmup_runs=1,
    )

    assert report.warmup_runs == 1

    assert report.summary.total_images == 2

    assert fake_detector.call_count == 3


def test_benchmark_records_failed_images():

    benchmark, _ = create_benchmark(
        failing_images=["bad.jpg"],
    )

    report = benchmark.run(
        [
            create_image("good.jpg"),
            create_image("bad.jpg"),
        ],
        warmup_runs=0,
    )

    assert report.summary.successful_images == 1

    assert report.summary.failed_images == 1

    failed = [
        result
        for result in report.image_results
        if not result.success
    ]

    assert len(failed) == 1

    assert "Synthetic detection failure" in failed[0].error


def test_benchmark_records_individual_results():

    benchmark, _ = create_benchmark()

    report = benchmark.run(
        [
            create_image("one.jpg"),
            create_image("two.jpg"),
        ],
        warmup_runs=0,
    )

    assert len(report.image_results) == 2

    assert report.image_results[0].source_name == "one.jpg"

    assert report.image_results[1].source_name == "two.jpg"


def test_latency_values_are_non_negative():

    benchmark, _ = create_benchmark()

    report = benchmark.run(
        [
            create_image("one.jpg"),
            create_image("two.jpg"),
        ],
        warmup_runs=0,
    )

    summary = report.summary

    assert summary.average_latency_ms >= 0

    assert summary.median_latency_ms >= 0

    assert summary.minimum_latency_ms >= 0

    assert summary.maximum_latency_ms >= 0

    assert summary.p95_latency_ms >= 0


def test_throughput_values_are_non_negative():

    benchmark, _ = create_benchmark()

    report = benchmark.run(
        [
            create_image("one.jpg"),
            create_image("two.jpg"),
        ],
        warmup_runs=0,
    )

    assert report.summary.images_per_second >= 0

    assert report.summary.faces_per_second >= 0


def test_empty_dataset_raises_error():

    benchmark, _ = create_benchmark()

    with pytest.raises(ValueError):

        benchmark.run(
            [],
            warmup_runs=0,
        )


def test_all_images_used_as_warmup_raises_error():

    benchmark, _ = create_benchmark()

    with pytest.raises(ValueError):

        benchmark.run(
            [
                create_image("one.jpg"),
            ],
            warmup_runs=1,
        )


def test_negative_warmup_raises_error():

    benchmark, _ = create_benchmark()

    with pytest.raises(ValueError):

        benchmark.run(
            [
                create_image("one.jpg"),
            ],
            warmup_runs=-1,
        )


def test_invalid_image_collection_raises_error():

    benchmark, _ = create_benchmark()

    with pytest.raises(TypeError):

        benchmark.run(
            "invalid",
            warmup_runs=0,
        )


def test_invalid_image_item_raises_error():

    benchmark, _ = create_benchmark()

    with pytest.raises(TypeError):

        benchmark.run(
            [
                "invalid",
            ],
            warmup_runs=0,
        )


def test_report_can_be_converted_to_dictionary():

    benchmark, _ = create_benchmark()

    report = benchmark.run(
        [
            create_image("one.jpg"),
        ],
        warmup_runs=0,
    )

    data = report.to_dict()

    assert "summary" in data

    assert "images" in data

    assert "total_images" in data["summary"]

    assert len(data["images"]) == 1


def test_unloaded_detector_raises_error():

    benchmark, _ = create_benchmark()

    benchmark.detector.runtime.is_loaded = False

    with pytest.raises(RuntimeError):

        benchmark.run(
            [
                create_image("one.jpg"),
            ],
            warmup_runs=0,
        )