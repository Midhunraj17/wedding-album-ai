import numpy as np
import pytest

from backend.services.image_loader import LoadedImage

from backend.services.detector import (
    FaceDetection,
    FacialLandmarks,
)

from backend.services.quality import (
    FaceQualityAssessor,
    QualityStatus,
)

from backend.services.face_aligner import (
    FaceAligner,
    FaceAlignmentError,
)

from backend.services.face_aligner import (
    FaceAligner,
)

from backend.services.recognizer import (
    FaceRecognizer,
    FaceRecognitionError,
)

from backend.services.embedding_normalizer import (
    EmbeddingNormalizer,
)

from backend.services.recognition_quality import (
    RecognitionQualityAssessor,
    RecognitionQualityStatus,
)

from backend.services.cosine_similarity import (
    CosineSimilarityEngine,
    CosineSimilarityError,
)


# ---------------------------------------------------------
# TEST RUNTIME
# ---------------------------------------------------------

class FakeArcFaceRuntime:

    def __init__(self, embeddings):

        self.embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        self.loaded = False

        self.inference_calls = 0

    def load(self):

        self.loaded = True

        class Metadata:

            output_shape = (1, 512)

        return Metadata()

    def run(self, tensor):

        if not self.loaded:
            raise RuntimeError(
                "Runtime has not been loaded."
            )

        self.inference_calls += 1

        batch_size = tensor.shape[0]

        if batch_size != len(self.embeddings):

            raise RuntimeError(
                "Unexpected inference batch size."
            )

        return [
            self.embeddings.copy()
        ]


class BrokenArcFaceRuntime(FakeArcFaceRuntime):

    def run(self, tensor):

        raise RuntimeError(
            "Simulated ArcFace inference failure."
        )


# ---------------------------------------------------------
# TEST DATA GENERATION
# ---------------------------------------------------------

def create_test_image():

    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(320, 320, 3),
        dtype=np.uint8,
    )

    return LoadedImage(
        image=image,
        width=320,
        height=320,
        format="JPEG",
        source_name="wedding_test.jpg",
    )


def create_detection(offset=0, confidence=0.98):

    template = FaceAligner.ARCFACE_TEMPLATE

    landmarks = (
        template * 1.2
        + np.array(
            [70.0 + offset, 30.0],
            dtype=np.float32,
        )
    )

    facial_landmarks = FacialLandmarks(
        left_eye=tuple(landmarks[0]),
        right_eye=tuple(landmarks[1]),
        nose=tuple(landmarks[2]),
        left_mouth=tuple(landmarks[3]),
        right_mouth=tuple(landmarks[4]),
    )

    return FaceDetection(
        x1=40.0 + offset,
        y1=30.0,
        x2=220.0 + offset,
        y2=220.0,
        confidence=confidence,
        landmarks=facial_landmarks,
    )


def create_test_embeddings():

    base = np.zeros(
        512,
        dtype=np.float32,
    )

    base[0] = 1.0

    similar = np.zeros(
        512,
        dtype=np.float32,
    )

    similar[0] = 1.0
    similar[1] = 0.01

    different = np.zeros(
        512,
        dtype=np.float32,
    )

    different[2] = 1.0

    return np.stack(
        [
            base,
            similar,
            different,
        ],
        axis=0,
    )


# ---------------------------------------------------------
# PIPELINE FIXTURE
# ---------------------------------------------------------

@pytest.fixture
def pipeline():

    image = create_test_image()

    detections = (
        create_detection(offset=0),
        create_detection(offset=5),
        create_detection(offset=10),
    )

    face_quality = FaceQualityAssessor()

    aligner = FaceAligner()

    runtime = FakeArcFaceRuntime(
        create_test_embeddings()
    )

    recognizer = FaceRecognizer(
        runtime=runtime
    )

    recognizer.load()

    normalizer = EmbeddingNormalizer()

    recognition_quality = RecognitionQualityAssessor()

    similarity = CosineSimilarityEngine()

    return {
        "image": image,
        "detections": detections,
        "face_quality": face_quality,
        "aligner": aligner,
        "runtime": runtime,
        "recognizer": recognizer,
        "normalizer": normalizer,
        "recognition_quality": recognition_quality,
        "similarity": similarity,
    }


# ---------------------------------------------------------
# 3.7.1 END-TO-END COMPONENT INTEGRATION
# ---------------------------------------------------------

def test_complete_recognition_pipeline(pipeline):

    image = pipeline["image"]

    detections = pipeline["detections"]

    # Step 1: Face quality assessment.

    face_quality_results = (
        pipeline["face_quality"].assess_many(
            image,
            detections,
        )
    )

    assert len(face_quality_results) == 3

    assert all(
        result.status == QualityStatus.ACCEPT
        for result in face_quality_results
    )

    # Step 2: Face alignment.

    aligned_faces = pipeline["aligner"].align_many(
        image,
        detections,
    )

    assert len(aligned_faces) == 3

    for face in aligned_faces:

        assert face.image.shape == (112, 112, 3)

        assert face.image.dtype == np.uint8

    # Step 3: Embedding extraction.

    raw_batch = pipeline["recognizer"].extract_many(
        aligned_faces
    )

    assert raw_batch.count == 3

    assert raw_batch.dimension == 512

    assert len(raw_batch.embeddings) == 3

    # Step 4: Embedding normalization.

    normalized_batch = (
        pipeline["normalizer"].normalize_many(
            raw_batch
        )
    )

    assert normalized_batch.count == 3

    for embedding in normalized_batch.embeddings:

        assert np.isclose(
            np.linalg.norm(
                embedding.vector.astype(np.float64)
            ),
            1.0,
            atol=1e-6,
        )

    # Step 5: Recognition quality assessment.

    quality_results = (
        pipeline["recognition_quality"].assess_many(
            normalized_batch
        )
    )

    assert quality_results.count == 3

    assert quality_results.accepted_count == 3

    assert quality_results.review_count == 0

    assert quality_results.rejected_count == 0

    # Step 6: Cosine similarity.

    similarity_matrix = pipeline["similarity"].pairwise(
        normalized_batch
    )

    assert similarity_matrix.matrix.shape == (3, 3)

    assert similarity_matrix.count == 3

    assert np.isfinite(
        similarity_matrix.matrix
    ).all()


# ---------------------------------------------------------
# 3.7.2 BATCH RECOGNITION VALIDATION
# ---------------------------------------------------------

def test_batch_recognition_preserves_face_count(pipeline):

    aligned_faces = pipeline["aligner"].align_many(
        pipeline["image"],
        pipeline["detections"],
    )

    result = pipeline["recognizer"].extract_many(
        aligned_faces
    )

    assert result.count == len(aligned_faces)


def test_batch_inference_uses_single_runtime_call(pipeline):

    aligned_faces = pipeline["aligner"].align_many(
        pipeline["image"],
        pipeline["detections"],
    )

    pipeline["recognizer"].extract_many(
        aligned_faces
    )

    assert pipeline["runtime"].inference_calls == 1


def test_batch_embeddings_preserve_input_order(pipeline):

    aligned_faces = pipeline["aligner"].align_many(
        pipeline["image"],
        pipeline["detections"],
    )

    result = pipeline["recognizer"].extract_many(
        aligned_faces
    )

    for index, embedding in enumerate(result.embeddings):

        assert embedding.source_bbox == (
            aligned_faces[index].source_bbox
        )


def test_batch_normalization_preserves_embedding_count(pipeline):

    aligned_faces = pipeline["aligner"].align_many(
        pipeline["image"],
        pipeline["detections"],
    )

    raw_batch = pipeline["recognizer"].extract_many(
        aligned_faces
    )

    normalized = pipeline["normalizer"].normalize_many(
        raw_batch
    )

    assert normalized.count == raw_batch.count


# ---------------------------------------------------------
# 3.7.3 METADATA AND EMBEDDING CONSISTENCY
# ---------------------------------------------------------

def test_embedding_metadata_survives_complete_pipeline(pipeline):

    aligned_faces = pipeline["aligner"].align_many(
        pipeline["image"],
        pipeline["detections"],
    )

    raw_batch = pipeline["recognizer"].extract_many(
        aligned_faces
    )

    normalized_batch = pipeline["normalizer"].normalize_many(
        raw_batch
    )

    for raw, normalized in zip(
        raw_batch.embeddings,
        normalized_batch.embeddings,
    ):

        assert normalized.dimension == raw.dimension

        assert normalized.model_name == raw.model_name

        assert normalized.confidence == raw.confidence

        assert normalized.source_bbox == raw.source_bbox


def test_embedding_vectors_are_float32(pipeline):

    aligned_faces = pipeline["aligner"].align_many(
        pipeline["image"],
        pipeline["detections"],
    )

    raw_batch = pipeline["recognizer"].extract_many(
        aligned_faces
    )

    normalized_batch = pipeline["normalizer"].normalize_many(
        raw_batch
    )

    for embedding in normalized_batch.embeddings:

        assert embedding.vector.dtype == np.float32


def test_normalized_embeddings_are_contiguous(pipeline):

    aligned_faces = pipeline["aligner"].align_many(
        pipeline["image"],
        pipeline["detections"],
    )

    raw_batch = pipeline["recognizer"].extract_many(
        aligned_faces
    )

    normalized_batch = pipeline["normalizer"].normalize_many(
        raw_batch
    )

    for embedding in normalized_batch.embeddings:

        assert embedding.vector.flags["C_CONTIGUOUS"]


# ---------------------------------------------------------
# 3.7.4 ERROR PROPAGATION
# ---------------------------------------------------------

def test_pipeline_rejects_invalid_image():

    aligner = FaceAligner()

    invalid_image = LoadedImage(
        image=np.zeros(
            (100, 100, 3),
            dtype=np.uint8,
        ),
        width=200,
        height=200,
        format="JPEG",
        source_name="invalid.jpg",
    )

    detection = create_detection()

    with pytest.raises(FaceAlignmentError):

        aligner.align(
            invalid_image,
            detection,
        )


def test_pipeline_rejects_missing_landmarks():

    image = create_test_image()

    detection = FaceDetection(
        x1=40,
        y1=30,
        x2=220,
        y2=220,
        confidence=0.98,
        landmarks=None,
    )

    with pytest.raises(Exception):

        FaceAligner().align(
            image,
            detection,
        )


def test_pipeline_rejects_invalid_runtime_output():

    image = create_test_image()

    detections = (
        create_detection(),
    )

    aligned_faces = FaceAligner().align_many(
        image,
        detections,
    )

    invalid_embeddings = np.zeros(
        (1, 512),
        dtype=np.float32,
    )

    runtime = FakeArcFaceRuntime(
        invalid_embeddings
    )

    recognizer = FaceRecognizer(
        runtime=runtime
    )

    recognizer.load()

    with pytest.raises(FaceRecognitionError):

        recognizer.extract_many(
            aligned_faces
        )


def test_pipeline_propagates_inference_failure():

    image = create_test_image()

    detections = (
        create_detection(),
    )

    aligned_faces = FaceAligner().align_many(
        image,
        detections,
    )

    runtime = BrokenArcFaceRuntime(
        create_test_embeddings()[:1]
    )

    recognizer = FaceRecognizer(
        runtime=runtime
    )

    recognizer.load()

    with pytest.raises(FaceRecognitionError):

        recognizer.extract_many(
            aligned_faces
        )


# ---------------------------------------------------------
# 3.7.5 SIMILARITY CONSISTENCY
# ---------------------------------------------------------

def test_same_identity_embeddings_have_high_similarity(pipeline):

    aligned_faces = pipeline["aligner"].align_many(
        pipeline["image"],
        pipeline["detections"],
    )

    raw_batch = pipeline["recognizer"].extract_many(
        aligned_faces
    )

    normalized_batch = pipeline["normalizer"].normalize_many(
        raw_batch
    )

    first = normalized_batch.embeddings[0]

    second = normalized_batch.embeddings[1]

    result = pipeline["similarity"].compare(
        first,
        second,
    )

    assert result.similarity > 0.99


def test_different_identity_embeddings_have_low_similarity(pipeline):

    aligned_faces = pipeline["aligner"].align_many(
        pipeline["image"],
        pipeline["detections"],
    )

    raw_batch = pipeline["recognizer"].extract_many(
        aligned_faces
    )

    normalized_batch = pipeline["normalizer"].normalize_many(
        raw_batch
    )

    first = normalized_batch.embeddings[0]

    third = normalized_batch.embeddings[2]

    result = pipeline["similarity"].compare(
        first,
        third,
    )

    assert abs(result.similarity) < 1e-6


def test_similarity_matrix_is_symmetric(pipeline):

    aligned_faces = pipeline["aligner"].align_many(
        pipeline["image"],
        pipeline["detections"],
    )

    raw_batch = pipeline["recognizer"].extract_many(
        aligned_faces
    )

    normalized_batch = pipeline["normalizer"].normalize_many(
        raw_batch
    )

    result = pipeline["similarity"].pairwise(
        normalized_batch
    )

    np.testing.assert_allclose(
        result.matrix,
        result.matrix.T,
        atol=1e-6,
    )


def test_similarity_matrix_diagonal_is_one(pipeline):

    aligned_faces = pipeline["aligner"].align_many(
        pipeline["image"],
        pipeline["detections"],
    )

    raw_batch = pipeline["recognizer"].extract_many(
        aligned_faces
    )

    normalized_batch = pipeline["normalizer"].normalize_many(
        raw_batch
    )

    result = pipeline["similarity"].pairwise(
        normalized_batch
    )

    np.testing.assert_allclose(
        np.diag(result.matrix),
        np.ones(3),
        atol=1e-6,
    )


def test_similarity_distance_is_consistent(pipeline):

    aligned_faces = pipeline["aligner"].align_many(
        pipeline["image"],
        pipeline["detections"],
    )

    raw_batch = pipeline["recognizer"].extract_many(
        aligned_faces
    )

    normalized_batch = pipeline["normalizer"].normalize_many(
        raw_batch
    )

    first = normalized_batch.embeddings[0]

    second = normalized_batch.embeddings[1]

    result = pipeline["similarity"].compare(
        first,
        second,
    )

    assert np.isclose(
        result.distance,
        1.0 - result.similarity,
        atol=1e-9,
    )


# ---------------------------------------------------------
# 3.7.6 REGRESSION TESTING
# ---------------------------------------------------------

def test_recognition_pipeline_is_deterministic():

    embeddings = create_test_embeddings()

    runtime_one = FakeArcFaceRuntime(
        embeddings
    )

    runtime_two = FakeArcFaceRuntime(
        embeddings
    )

    image = create_test_image()

    detections = (
        create_detection(offset=0),
        create_detection(offset=5),
        create_detection(offset=10),
    )

    aligner = FaceAligner()

    aligned_faces = aligner.align_many(
        image,
        detections,
    )

    recognizer_one = FaceRecognizer(
        runtime=runtime_one
    )

    recognizer_two = FaceRecognizer(
        runtime=runtime_two
    )

    recognizer_one.load()

    recognizer_two.load()

    batch_one = recognizer_one.extract_many(
        aligned_faces
    )

    batch_two = recognizer_two.extract_many(
        aligned_faces
    )

    normalized_one = EmbeddingNormalizer().normalize_many(
        batch_one
    )

    normalized_two = EmbeddingNormalizer().normalize_many(
        batch_two
    )

    for first, second in zip(
        normalized_one.embeddings,
        normalized_two.embeddings,
    ):

        np.testing.assert_array_equal(
            first.vector,
            second.vector,
        )


def test_quality_rejection_is_distinguished_from_review():

    assessor = FaceQualityAssessor()

    image = create_test_image()

    detections = (
        create_detection(
            confidence=0.45
        ),
        create_detection(
            confidence=0.10
        ),
    )

    results = assessor.assess_many(
        image,
        detections,
    )

    assert results[0].status == QualityStatus.REVIEW

    assert results[1].status == QualityStatus.REJECT


def test_recognition_quality_rejection_is_distinguished():

    assessor = RecognitionQualityAssessor()

    from backend.services.recognizer import FaceEmbedding

    vector = np.ones(
        512,
        dtype=np.float32,
    )

    embeddings = [
        FaceEmbedding(
            vector=vector,
            dimension=512,
            model_name="arcface_r100",
            confidence=0.45,
            source_bbox=(10.0, 20.0, 100.0, 110.0),
        ),
        FaceEmbedding(
            vector=vector,
            dimension=512,
            model_name="arcface_r100",
            confidence=0.10,
            source_bbox=(10.0, 20.0, 100.0, 110.0),
        ),
    ]

    results = assessor.assess_many(
        embeddings
    )

    assert results.results[0].status == (
        RecognitionQualityStatus.REVIEW
    )

    assert results.results[1].status == (
        RecognitionQualityStatus.REJECT
    )