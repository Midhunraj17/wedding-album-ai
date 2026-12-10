import numpy as np
import pytest

from backend.services.face_aligner import AlignedFace

from backend.services.recognizer import (
    FaceRecognizer,
    FaceRecognitionError,
)


class FakeRuntime:

    def __init__(self):

        self.loaded = False

    def load(self):

        self.loaded = True

        class Metadata:
            output_shape = (1, 512)

        return Metadata()

    def run(self, tensor):

        count = tensor.shape[0]

        return [
            np.ones(
                (count, 512),
                dtype=np.float32,
            )
        ]


class InvalidOutputRuntime(FakeRuntime):

    def run(self, tensor):

        count = tensor.shape[0]

        return [
            np.full(
                (count, 512),
                np.nan,
                dtype=np.float32,
            )
        ]


class WrongDimensionRuntime(FakeRuntime):

    def run(self, tensor):

        count = tensor.shape[0]

        return [
            np.ones(
                (count, 256),
                dtype=np.float32,
            )
        ]


def create_aligned_face(color=(120, 100, 80)):

    image = np.full(
        (112, 112, 3),
        color,
        dtype=np.uint8,
    )

    return AlignedFace(
        image=image,
        width=112,
        height=112,
        source_bbox=(10.0, 20.0, 100.0, 110.0),
        confidence=0.95,
        landmarks=np.zeros(
            (5, 2),
            dtype=np.float32,
        ),
        transformation_matrix=np.eye(
            2, 3,
            dtype=np.float32,
        ),
    )


@pytest.fixture
def recognizer():

    instance = FaceRecognizer(
        runtime=FakeRuntime()
    )

    instance.load()

    return instance


def test_recognizer_loads():

    runtime = FakeRuntime()

    recognizer = FaceRecognizer(
        runtime=runtime
    )

    recognizer.load()

    assert recognizer.is_loaded

    assert runtime.loaded


def test_extracts_512_dimensional_embedding(recognizer):

    face = create_aligned_face()

    result = recognizer.extract(face)

    assert result.vector.shape == (512,)

    assert result.vector.dtype == np.float32

    assert result.dimension == 512

    assert result.model_name == "arcface_r100"


def test_embedding_contains_finite_values(recognizer):

    result = recognizer.extract(
        create_aligned_face()
    )

    assert np.isfinite(result.vector).all()


def test_embedding_preserves_face_metadata(recognizer):

    face = create_aligned_face()

    result = recognizer.extract(face)

    assert result.confidence == face.confidence

    assert result.source_bbox == face.source_bbox


def test_extract_many_returns_correct_count(recognizer):

    faces = [
        create_aligned_face(),
        create_aligned_face((100, 120, 140)),
        create_aligned_face((80, 90, 110)),
    ]

    result = recognizer.extract_many(faces)

    assert result.count == 3

    assert len(result.embeddings) == 3

    assert result.dimension == 512

    for embedding in result.embeddings:
        assert embedding.vector.shape == (512,)


def test_empty_batch_raises_error(recognizer):

    with pytest.raises(FaceRecognitionError):
        recognizer.extract_many([])


def test_extract_before_loading_raises_error():

    recognizer = FaceRecognizer(
        runtime=FakeRuntime()
    )

    with pytest.raises(FaceRecognitionError):
        recognizer.extract(
            create_aligned_face()
        )


def test_nan_output_raises_error():

    recognizer = FaceRecognizer(
        runtime=InvalidOutputRuntime()
    )

    recognizer.load()

    with pytest.raises(FaceRecognitionError):
        recognizer.extract(
            create_aligned_face()
        )


def test_wrong_embedding_dimension_raises_error():

    recognizer = FaceRecognizer(
        runtime=WrongDimensionRuntime()
    )

    recognizer.load()

    with pytest.raises(FaceRecognitionError):
        recognizer.extract(
            create_aligned_face()
        )


def test_zero_embedding_raises_error():

    class ZeroRuntime(FakeRuntime):

        def run(self, tensor):

            return [
                np.zeros(
                    (tensor.shape[0], 512),
                    dtype=np.float32,
                )
            ]

    recognizer = FaceRecognizer(
        runtime=ZeroRuntime()
    )

    recognizer.load()

    with pytest.raises(FaceRecognitionError):
        recognizer.extract(
            create_aligned_face()
        )