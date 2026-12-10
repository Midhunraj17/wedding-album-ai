from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.services.face_aligner import AlignedFace

from backend.services.recognizer import FaceRecognizer

from backend.services.embedding_normalizer import (
    EmbeddingNormalizer,
)

from backend.services.recognition_benchmark import (
    RecognitionBenchmark,
    RecognitionBenchmarkReport,
)


class FakeRuntime:

    def __init__(self):

        self.loaded = False

        self.cpu_threads = 4

        self.call_count = 0

    @property
    def is_loaded(self):

        return self.loaded

    def load(self):

        self.loaded = True

        return SimpleNamespace(
            model_path=Path("fake_arcface.onnx"),
            providers=("CPUExecutionProvider",),
            output_shape=(1, 512),
        )

    def run(self, tensor):

        self.call_count += 1

        count = tensor.shape[0]

        output = np.ones(
            (count, 512),
            dtype=np.float32,
        )

        output[:, 1] = 0.5

        return [output]


def create_aligned_face(
    color=(120, 100, 80),
):

    image = np.full(
        (112, 112, 3),
        color,
        dtype=np.uint8,
    )

    return AlignedFace(
        image=image,
        width=112,
        height=112,
        source_bbox=(
            10.0,
            20.0,
            100.0,
            110.0,
        ),
        confidence=0.95,
        landmarks=np.zeros(
            (5, 2),
            dtype=np.float32,
        ),
        transformation_matrix=np.eye(
            2,
            3,
            dtype=np.float32,
        ),
    )


@pytest.fixture
def benchmark():

    runtime = FakeRuntime()

    recognizer = FaceRecognizer(
        runtime=runtime
    )

    normalizer = EmbeddingNormalizer()

    instance = RecognitionBenchmark(
        recognizer=recognizer,
        normalizer=normalizer,
    )

    return instance


@pytest.fixture
def faces():

    return [
        create_aligned_face(),
        create_aligned_face((100, 120, 140)),
        create_aligned_face((80, 90, 110)),
        create_aligned_face((150, 130, 100)),
    ]


def test_benchmark_returns_report(
    benchmark,
    faces,
):

    report = benchmark.run(
        faces,
        warmup_runs=1,
        repeats=2,
    )

    assert isinstance(
        report,
        RecognitionBenchmarkReport,
    )


def test_model_is_loaded(
    benchmark,
    faces,
):

    benchmark.run(
        faces,
        warmup_runs=0,
        repeats=1,
    )

    assert benchmark.recognizer.is_loaded


def test_model_load_time_is_non_negative(
    benchmark,
    faces,
):

    report = benchmark.run(
        faces,
        warmup_runs=0,
        repeats=1,
    )

    assert report.model_load_time_ms >= 0


def test_model_providers_are_reported(
    benchmark,
    faces,
):

    report = benchmark.run(
        faces,
        warmup_runs=0,
        repeats=1,
    )

    assert (
        "CPUExecutionProvider"
        in report.model_providers
    )


def test_single_face_latency_is_reported(
    benchmark,
    faces,
):

    report = benchmark.run(
        faces,
        warmup_runs=0,
        repeats=2,
    )

    latency = report.single_face_latency

    assert latency.samples == 8

    assert latency.average_ms >= 0

    assert latency.median_ms >= 0

    assert latency.p50_ms >= 0

    assert latency.p95_ms >= 0


def test_batch_sizes_are_reported(
    benchmark,
    faces,
):

    report = benchmark.run(
        faces,
        warmup_runs=0,
        repeats=1,
        batch_sizes=(1, 2, 4),
    )

    sizes = [
        result.batch_size
        for result in report.batch_results
    ]

    assert sizes == [1, 2, 4]


def test_batch_face_counts_are_correct(
    benchmark,
    faces,
):

    report = benchmark.run(
        faces,
        warmup_runs=0,
        repeats=1,
        batch_sizes=(2,),
    )

    result = report.batch_results[0]

    assert result.faces_processed == 4

    assert result.batch_count == 2


def test_batch_throughput_is_non_negative(
    benchmark,
    faces,
):

    report = benchmark.run(
        faces,
        warmup_runs=0,
        repeats=1,
    )

    for result in report.batch_results:

        assert result.faces_per_second >= 0


def test_warmup_count_is_recorded(
    benchmark,
    faces,
):

    report = benchmark.run(
        faces,
        warmup_runs=2,
        repeats=1,
    )

    assert report.warmup_runs == 2


def test_warmup_is_capped_by_sample_count(
    benchmark,
    faces,
):

    report = benchmark.run(
        faces[:1],
        warmup_runs=10,
        repeats=1,
    )

    assert report.warmup_runs == 1


def test_sample_limit_is_respected(
    benchmark,
    faces,
):

    report = benchmark.run(
        faces,
        warmup_runs=0,
        repeats=1,
        sample_limit=2,
    )

    assert report.total_available_faces == 4

    assert report.benchmarked_faces == 2


def test_stage_timings_are_reported(
    benchmark,
    faces,
):

    report = benchmark.run(
        faces,
        warmup_runs=0,
        repeats=1,
    )

    stages = report.stage_timings

    assert stages.preprocessing.average_ms >= 0

    assert stages.inference.average_ms >= 0

    assert stages.normalization.average_ms >= 0

    assert stages.end_to_end.average_ms >= 0


def test_report_contains_all_stages(
    benchmark,
    faces,
):

    report = benchmark.run(
        faces,
        warmup_runs=0,
        repeats=1,
    )

    stages = report.to_dict()["stage_timings"]

    assert "preprocessing" in stages

    assert "inference" in stages

    assert "normalization" in stages

    assert "end_to_end" in stages


def test_report_can_be_serialized(
    benchmark,
    faces,
):

    report = benchmark.run(
        faces,
        warmup_runs=0,
        repeats=1,
    )

    data = report.to_dict()

    assert isinstance(data, dict)

    assert "model_path" in data

    assert "single_face_latency" in data

    assert "batch_results" in data

    assert "stage_timings" in data


def test_empty_faces_are_rejected(
    benchmark,
):

    with pytest.raises(ValueError):

        benchmark.run(
            [],
            warmup_runs=0,
            repeats=1,
        )


def test_invalid_face_type_is_rejected(
    benchmark,
):

    with pytest.raises(TypeError):

        benchmark.run(
            ["invalid"],
            warmup_runs=0,
            repeats=1,
        )


def test_invalid_warmup_is_rejected(
    benchmark,
    faces,
):

    with pytest.raises(ValueError):

        benchmark.run(
            faces,
            warmup_runs=-1,
        )


def test_invalid_repeats_are_rejected(
    benchmark,
    faces,
):

    with pytest.raises(ValueError):

        benchmark.run(
            faces,
            repeats=0,
        )


def test_empty_batch_sizes_are_rejected(
    benchmark,
    faces,
):

    with pytest.raises(ValueError):

        benchmark.run(
            faces,
            batch_sizes=(),
        )


def test_invalid_batch_size_is_rejected(
    benchmark,
    faces,
):

    with pytest.raises(ValueError):

        benchmark.run(
            faces,
            batch_sizes=(1, 0, 4),
        )


def test_invalid_sample_limit_is_rejected(
    benchmark,
    faces,
):

    with pytest.raises(ValueError):

        benchmark.run(
            faces,
            sample_limit=0,
        )


def test_already_loaded_model_is_detected(
    benchmark,
    faces,
):

    benchmark.recognizer.load()

    report = benchmark.run(
        faces,
        warmup_runs=0,
        repeats=1,
    )

    assert report.model_was_already_loaded is True

    assert report.model_load_time_ms == 0.0