import numpy as np
import pytest

from dataclasses import replace

from backend.services.recognizer import (
    FaceEmbedding,
    FaceEmbeddingBatch,
)

from backend.services.embedding_normalizer import (
    EmbeddingNormalizer,
    NormalizedFaceEmbedding,
    NormalizedEmbeddingBatch,
)

from backend.services.recognition_quality import (
    RecognitionQualityAssessor,
    RecognitionQualityConfig,
    RecognitionQualityError,
    RecognitionQualityStatus,
)


def create_embedding(
    seed=42,
    confidence=0.95,
    model_name="arcface_r100",
    vector=None,
):

    if vector is None:

        vector = np.random.default_rng(seed).normal(
            size=512
        ).astype(np.float32)

    return FaceEmbedding(
        vector=vector,
        dimension=512,
        model_name=model_name,
        confidence=confidence,
        source_bbox=(10.0, 20.0, 100.0, 110.0),
    )


def create_normalized_embedding(
    seed=42,
    confidence=0.95,
    model_name="arcface_r100",
):

    raw = create_embedding(
        seed=seed,
        confidence=confidence,
        model_name=model_name,
    )

    return EmbeddingNormalizer().normalize(
        raw
    )


@pytest.fixture
def assessor():

    return RecognitionQualityAssessor()


@pytest.fixture
def embedding():

    return create_embedding()


@pytest.fixture
def normalized_embedding():

    return create_normalized_embedding()


def test_assessor_returns_result(
    assessor,
    embedding,
):

    result = assessor.assess(
        embedding
    )

    assert result.status == RecognitionQualityStatus.ACCEPT


def test_result_contains_quality_score(
    assessor,
    embedding,
):

    result = assessor.assess(
        embedding
    )

    assert result.quality_score == 95.0


def test_quality_score_is_between_zero_and_hundred(
    assessor,
    embedding,
):

    result = assessor.assess(
        embedding
    )

    assert 0 <= result.quality_score <= 100


def test_valid_raw_embedding_is_accepted(
    assessor,
    embedding,
):

    result = assessor.assess(
        embedding
    )

    assert result.is_acceptable

    assert not result.requires_review

    assert not result.is_rejected


def test_valid_normalized_embedding_is_accepted(
    assessor,
    normalized_embedding,
):

    result = assessor.assess(
        normalized_embedding
    )

    assert result.is_acceptable

    assert result.is_normalized


def test_raw_embedding_is_not_marked_normalized(
    assessor,
    embedding,
):

    result = assessor.assess(
        embedding
    )

    assert result.is_normalized is False


def test_normalized_embedding_has_unit_norm(
    assessor,
    normalized_embedding,
):

    result = assessor.assess(
        normalized_embedding
    )

    assert np.isclose(
        result.embedding_norm,
        1.0,
        atol=1e-4,
    )


def test_embedding_dimension_is_preserved(
    assessor,
    embedding,
):

    result = assessor.assess(
        embedding
    )

    assert result.embedding_dimension == 512


def test_model_name_is_preserved(
    assessor,
    embedding,
):

    result = assessor.assess(
        embedding
    )

    assert result.model_name == "arcface_r100"


def test_low_confidence_requires_review():

    assessor = RecognitionQualityAssessor()

    embedding = create_embedding(
        confidence=0.45
    )

    result = assessor.assess(
        embedding
    )

    assert result.status == RecognitionQualityStatus.REVIEW

    assert "moderate_embedding_detection_confidence" in result.issues


def test_very_low_confidence_is_rejected():

    assessor = RecognitionQualityAssessor()

    embedding = create_embedding(
        confidence=0.20
    )

    result = assessor.assess(
        embedding
    )

    assert result.status == RecognitionQualityStatus.REJECT

    assert "low_embedding_detection_confidence" in result.issues


def test_confidence_at_minimum_is_review():

    assessor = RecognitionQualityAssessor()

    embedding = create_embedding(
        confidence=0.30
    )

    result = assessor.assess(
        embedding
    )

    assert result.status == RecognitionQualityStatus.REVIEW


def test_confidence_at_recommended_threshold_is_accepted():

    assessor = RecognitionQualityAssessor()

    embedding = create_embedding(
        confidence=0.60
    )

    result = assessor.assess(
        embedding
    )

    assert result.status == RecognitionQualityStatus.ACCEPT


def test_zero_embedding_is_rejected(assessor):

    embedding = create_embedding(
        vector=np.zeros(
            512,
            dtype=np.float32,
        )
    )

    with pytest.raises(RecognitionQualityError):
        assessor.assess(embedding)


def test_near_zero_embedding_is_rejected(assessor):

    embedding = create_embedding(
        vector=np.full(
            512,
            1e-15,
            dtype=np.float32,
        )
    )

    with pytest.raises(RecognitionQualityError):
        assessor.assess(embedding)


def test_nan_embedding_is_rejected(assessor):

    vector = np.ones(
        512,
        dtype=np.float32,
    )

    vector[10] = np.nan

    embedding = create_embedding(
        vector=vector
    )

    with pytest.raises(RecognitionQualityError):
        assessor.assess(embedding)


def test_infinite_embedding_is_rejected(assessor):

    vector = np.ones(
        512,
        dtype=np.float32,
    )

    vector[10] = np.inf

    embedding = create_embedding(
        vector=vector
    )

    with pytest.raises(RecognitionQualityError):
        assessor.assess(embedding)


def test_wrong_embedding_dimension_is_rejected(assessor):

    embedding = create_embedding(
        vector=np.ones(
            256,
            dtype=np.float32,
        )
    )

    with pytest.raises(RecognitionQualityError):
        assessor.assess(embedding)


def test_wrong_dtype_is_rejected(assessor):

    embedding = create_embedding(
        vector=np.ones(
            512,
            dtype=np.float64,
        )
    )

    with pytest.raises(RecognitionQualityError):
        assessor.assess(embedding)


def test_two_dimensional_embedding_is_rejected(assessor):

    embedding = create_embedding(
        vector=np.ones(
            (1, 512),
            dtype=np.float32,
        )
    )

    with pytest.raises(RecognitionQualityError):
        assessor.assess(embedding)


def test_invalid_model_name_is_rejected(assessor):

    embedding = create_embedding(
        model_name=""
    )

    with pytest.raises(RecognitionQualityError):
        assessor.assess(embedding)


def test_invalid_bbox_is_rejected(assessor):

    embedding = create_embedding()

    invalid = replace(
        embedding,
        source_bbox=(10.0, 20.0, 5.0, 10.0),
    )

    with pytest.raises(RecognitionQualityError):
        assessor.assess(invalid)


def test_non_finite_bbox_is_rejected(assessor):

    embedding = create_embedding()

    invalid = replace(
        embedding,
        source_bbox=(10.0, 20.0, np.nan, 110.0),
    )

    with pytest.raises(RecognitionQualityError):
        assessor.assess(invalid)


def test_invalid_confidence_is_rejected(assessor):

    embedding = create_embedding()

    invalid = replace(
        embedding,
        confidence=1.5,
    )

    with pytest.raises(RecognitionQualityError):
        assessor.assess(invalid)


def test_non_normalized_normalized_embedding_is_rejected(assessor):

    embedding = create_normalized_embedding()

    invalid = replace(
        embedding,
        vector=embedding.vector * 2.0,
    )

    with pytest.raises(RecognitionQualityError):
        assessor.assess(invalid)


def test_inconsistent_normalized_norm_metadata_is_rejected(assessor):

    embedding = create_normalized_embedding()

    invalid = replace(
        embedding,
        normalized_norm=0.5,
    )

    with pytest.raises(RecognitionQualityError):
        assessor.assess(invalid)


def test_batch_assessment_returns_correct_count(assessor):

    embeddings = [
        create_embedding(seed=1),
        create_embedding(seed=2),
        create_embedding(seed=3),
    ]

    result = assessor.assess_many(
        embeddings
    )

    assert result.count == 3

    assert len(result.results) == 3


def test_batch_assessment_counts_statuses(assessor):

    embeddings = [
        create_embedding(
            seed=1,
            confidence=0.95,
        ),
        create_embedding(
            seed=2,
            confidence=0.45,
        ),
        create_embedding(
            seed=3,
            confidence=0.20,
        ),
    ]

    result = assessor.assess_many(
        embeddings
    )

    assert result.accepted_count == 1

    assert result.review_count == 1

    assert result.rejected_count == 1


def test_batch_accepts_face_embedding_batch(assessor):

    embeddings = (
        create_embedding(seed=1),
        create_embedding(seed=2),
    )

    batch = FaceEmbeddingBatch(
        embeddings=embeddings,
        count=2,
        dimension=512,
        model_name="arcface_r100",
    )

    result = assessor.assess_many(
        batch
    )

    assert result.count == 2

    assert result.accepted_count == 2


def test_batch_accepts_normalized_embedding_batch(assessor):

    embeddings = (
        create_normalized_embedding(seed=1),
        create_normalized_embedding(seed=2),
    )

    batch = NormalizedEmbeddingBatch(
        embeddings=embeddings,
        count=2,
        dimension=512,
        model_name="arcface_r100",
    )

    result = assessor.assess_many(
        batch
    )

    assert result.count == 2

    assert result.accepted_count == 2

    assert all(
        item.is_normalized
        for item in result.results
    )


def test_batch_rejects_empty_input(assessor):

    with pytest.raises(RecognitionQualityError):
        assessor.assess_many([])


def test_batch_rejects_invalid_count(assessor):

    embeddings = (
        create_embedding(seed=1),
        create_embedding(seed=2),
    )

    batch = FaceEmbeddingBatch(
        embeddings=embeddings,
        count=5,
        dimension=512,
        model_name="arcface_r100",
    )

    with pytest.raises(RecognitionQualityError):
        assessor.assess_many(batch)


def test_batch_rejects_invalid_dimension(assessor):

    embeddings = (
        create_embedding(seed=1),
    )

    batch = FaceEmbeddingBatch(
        embeddings=embeddings,
        count=1,
        dimension=256,
        model_name="arcface_r100",
    )

    with pytest.raises(RecognitionQualityError):
        assessor.assess_many(batch)


def test_batch_rejects_inconsistent_models(assessor):

    embeddings = [
        create_embedding(
            seed=1,
            model_name="arcface_r100",
        ),
        create_embedding(
            seed=2,
            model_name="another_model",
        ),
    ]

    with pytest.raises(RecognitionQualityError):
        assessor.assess_many(embeddings)


def test_all_acceptable_property(assessor):

    embeddings = [
        create_embedding(seed=1),
        create_embedding(seed=2),
    ]

    result = assessor.assess_many(
        embeddings
    )

    assert result.all_acceptable is True


def test_all_acceptable_false_when_review_exists(assessor):

    embeddings = [
        create_embedding(
            seed=1,
            confidence=0.95,
        ),
        create_embedding(
            seed=2,
            confidence=0.45,
        ),
    ]

    result = assessor.assess_many(
        embeddings
    )

    assert result.all_acceptable is False


def test_invalid_embedding_dimension_configuration():

    with pytest.raises(ValueError):

        RecognitionQualityConfig(
            embedding_dimension=0
        )


def test_invalid_confidence_configuration():

    with pytest.raises(ValueError):

        RecognitionQualityConfig(
            minimum_confidence=1.5
        )


def test_recommended_confidence_cannot_be_lower():

    with pytest.raises(ValueError):

        RecognitionQualityConfig(
            minimum_confidence=0.70,
            recommended_confidence=0.50,
        )


def test_invalid_norm_tolerance_configuration():

    with pytest.raises(ValueError):

        RecognitionQualityConfig(
            normalized_norm_tolerance=0
        )