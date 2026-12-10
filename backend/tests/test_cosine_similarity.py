import numpy as np
import pytest

from backend.services.recognizer import FaceEmbedding

from backend.services.embedding_normalizer import (
    EmbeddingNormalizer,
    NormalizedEmbeddingBatch,
    EmbeddingNormalizationError,
)

from backend.services.cosine_similarity import (
    CosineSimilarityEngine,
    CosineSimilarityError,
)


def create_embedding(
    vector=None,
    model_name="arcface_r100",
    confidence=0.95,
    seed=42,
):

    if vector is None:

        vector = np.random.default_rng(seed).normal(
            size=512
        ).astype(np.float32)

    raw_embedding = FaceEmbedding(
        vector=vector,
        dimension=512,
        model_name=model_name,
        confidence=confidence,
        source_bbox=(10.0, 20.0, 100.0, 110.0),
    )

    normalizer = EmbeddingNormalizer()

    return normalizer.normalize(
        raw_embedding
    )


@pytest.fixture
def engine():

    return CosineSimilarityEngine()


def test_identical_embeddings_have_similarity_one(engine):

    embedding = create_embedding()

    result = engine.compare(
        embedding,
        embedding,
    )

    assert np.isclose(
        result.similarity,
        1.0,
        atol=1e-6,
    )

    assert np.isclose(
        result.distance,
        0.0,
        atol=1e-6,
    )


def test_opposite_embeddings_have_similarity_minus_one(engine):

    vector = np.zeros(
        512,
        dtype=np.float32,
    )

    vector[0] = 1.0

    opposite_vector = -vector

    first = create_embedding(
        vector=vector
    )

    second = create_embedding(
        vector=opposite_vector
    )

    result = engine.compare(
        first,
        second,
    )

    assert np.isclose(
        result.similarity,
        -1.0,
        atol=1e-6,
    )

    assert np.isclose(
        result.distance,
        2.0,
        atol=1e-6,
    )


def test_orthogonal_embeddings_have_zero_similarity(engine):

    first_vector = np.zeros(
        512,
        dtype=np.float32,
    )

    second_vector = np.zeros(
        512,
        dtype=np.float32,
    )

    first_vector[0] = 1.0
    second_vector[1] = 1.0

    first = create_embedding(
        vector=first_vector
    )

    second = create_embedding(
        vector=second_vector
    )

    result = engine.compare(
        first,
        second,
    )

    assert np.isclose(
        result.similarity,
        0.0,
        atol=1e-6,
    )


def test_similarity_is_symmetric(engine):

    first = create_embedding(
        seed=10
    )

    second = create_embedding(
        seed=20
    )

    forward = engine.similarity(
        first,
        second,
    )

    backward = engine.similarity(
        second,
        first,
    )

    assert np.isclose(
        forward,
        backward,
        atol=1e-7,
    )


def test_similarity_is_within_valid_range(engine):

    first = create_embedding(
        seed=100
    )

    second = create_embedding(
        seed=200
    )

    result = engine.similarity(
        first,
        second,
    )

    assert -1.0 <= result <= 1.0


def test_distance_is_one_minus_similarity(engine):

    first = create_embedding(
        seed=10
    )

    second = create_embedding(
        seed=20
    )

    result = engine.compare(
        first,
        second,
    )

    assert np.isclose(
        result.distance,
        1.0 - result.similarity,
        atol=1e-7,
    )


def test_similarity_method_returns_float(engine):

    first = create_embedding()
    second = create_embedding(seed=50)

    result = engine.similarity(
        first,
        second,
    )

    assert isinstance(
        result,
        float,
    )


def test_distance_method_returns_float(engine):

    first = create_embedding()
    second = create_embedding(seed=50)

    result = engine.distance(
        first,
        second,
    )

    assert isinstance(
        result,
        float,
    )


def test_result_preserves_model_name(engine):

    first = create_embedding()
    second = create_embedding(seed=50)

    result = engine.compare(
        first,
        second,
    )

    assert result.model_name == "arcface_r100"


def test_different_models_cannot_be_compared(engine):

    first = create_embedding(
        model_name="arcface_r100"
    )

    second = create_embedding(
        model_name="another_model"
    )

    with pytest.raises(CosineSimilarityError):
        engine.compare(
            first,
            second,
        )


def test_raw_face_embedding_is_rejected(engine):

    raw = FaceEmbedding(
        vector=np.ones(
            512,
            dtype=np.float32,
        ),
        dimension=512,
        model_name="arcface_r100",
        confidence=0.95,
        source_bbox=(10.0, 20.0, 100.0, 110.0),
    )

    with pytest.raises(TypeError):
        engine.compare(
            raw,
            create_embedding(),
        )


def test_invalid_embedding_dimension_is_rejected(engine):

    from backend.services.embedding_normalizer import (
        NormalizedFaceEmbedding,
    )

    invalid = NormalizedFaceEmbedding(
        vector=np.ones(
            256,
            dtype=np.float32,
        ) / 16.0,
        dimension=256,
        model_name="arcface_r100",
        confidence=0.95,
        source_bbox=(10.0, 20.0, 100.0, 110.0),
        original_norm=16.0,
        normalized_norm=1.0,
    )

    valid = create_embedding()

    with pytest.raises(CosineSimilarityError):
        engine.compare(
            invalid,
            valid,
        )


def test_non_normalized_embedding_is_rejected(engine):

    embedding = create_embedding()

    invalid = embedding.vector * 2.0

    from dataclasses import replace

    invalid_embedding = replace(
        embedding,
        vector=invalid.astype(np.float32),
    )

    with pytest.raises(CosineSimilarityError):
        engine.similarity(
            invalid_embedding,
            create_embedding(),
        )


def test_nan_embedding_is_rejected(engine):

    embedding = create_embedding()

    invalid = embedding.vector.copy()
    invalid[0] = np.nan

    from dataclasses import replace

    invalid_embedding = replace(
        embedding,
        vector=invalid,
    )

    with pytest.raises(CosineSimilarityError):
        engine.similarity(
            invalid_embedding,
            create_embedding(),
        )


def test_infinite_embedding_is_rejected(engine):

    embedding = create_embedding()

    invalid = embedding.vector.copy()
    invalid[0] = np.inf

    from dataclasses import replace

    invalid_embedding = replace(
        embedding,
        vector=invalid,
    )

    with pytest.raises(CosineSimilarityError):
        engine.similarity(
            invalid_embedding,
            create_embedding(),
        )


def test_pairwise_similarity_matrix_shape(engine):

    embeddings = [
        create_embedding(seed=1),
        create_embedding(seed=2),
        create_embedding(seed=3),
    ]

    result = engine.pairwise(
        embeddings
    )

    assert result.matrix.shape == (3, 3)

    assert result.count == 3


def test_pairwise_matrix_diagonal_is_one(engine):

    embeddings = [
        create_embedding(seed=1),
        create_embedding(seed=2),
        create_embedding(seed=3),
    ]

    result = engine.pairwise(
        embeddings
    )

    diagonal = np.diag(
        result.matrix
    )

    np.testing.assert_allclose(
        diagonal,
        np.ones(3),
        atol=1e-6,
    )


def test_pairwise_matrix_is_symmetric(engine):

    embeddings = [
        create_embedding(seed=1),
        create_embedding(seed=2),
        create_embedding(seed=3),
    ]

    result = engine.pairwise(
        embeddings
    )

    np.testing.assert_allclose(
        result.matrix,
        result.matrix.T,
        atol=1e-6,
    )


def test_pairwise_matrix_values_are_valid(engine):

    embeddings = [
        create_embedding(seed=1),
        create_embedding(seed=2),
        create_embedding(seed=3),
    ]

    result = engine.pairwise(
        embeddings
    )

    assert np.all(
        result.matrix >= -1.0
    )

    assert np.all(
        result.matrix <= 1.0
    )


def test_pairwise_matrix_uses_float32(engine):

    embeddings = [
        create_embedding(seed=1),
        create_embedding(seed=2),
    ]

    result = engine.pairwise(
        embeddings
    )

    assert result.matrix.dtype == np.float32


def test_pairwise_matrix_preserves_model_name(engine):

    embeddings = [
        create_embedding(seed=1),
        create_embedding(seed=2),
    ]

    result = engine.pairwise(
        embeddings
    )

    assert result.model_name == "arcface_r100"


def test_pairwise_accepts_normalized_embedding_batch(engine):

    embeddings = (
        create_embedding(seed=1),
        create_embedding(seed=2),
    )

    batch = NormalizedEmbeddingBatch(
        embeddings=embeddings,
        count=2,
        dimension=512,
        model_name="arcface_r100",
    )

    result = engine.pairwise(
        batch
    )

    assert result.matrix.shape == (2, 2)


def test_pairwise_rejects_empty_batch(engine):

    with pytest.raises(CosineSimilarityError):
        engine.pairwise([])


def test_pairwise_rejects_inconsistent_models(engine):

    embeddings = [
        create_embedding(
            model_name="arcface_r100",
            seed=1,
        ),
        create_embedding(
            model_name="another_model",
            seed=2,
        ),
    ]

    with pytest.raises(CosineSimilarityError):
        engine.pairwise(
            embeddings
        )


def test_pairwise_rejects_invalid_batch_count(engine):

    embeddings = (
        create_embedding(seed=1),
        create_embedding(seed=2),
    )

    batch = NormalizedEmbeddingBatch(
        embeddings=embeddings,
        count=5,
        dimension=512,
        model_name="arcface_r100",
    )

    with pytest.raises(CosineSimilarityError):
        engine.pairwise(
            batch
        )


def test_pairwise_rejects_invalid_batch_dimension(engine):

    embeddings = (
        create_embedding(seed=1),
    )

    batch = NormalizedEmbeddingBatch(
        embeddings=embeddings,
        count=1,
        dimension=256,
        model_name="arcface_r100",
    )

    with pytest.raises(CosineSimilarityError):
        engine.pairwise(
            batch
        )


def test_invalid_embedding_dimension_configuration():

    with pytest.raises(ValueError):
        CosineSimilarityEngine(
            embedding_dimension=0
        )


def test_invalid_norm_tolerance_configuration():

    with pytest.raises(ValueError):
        CosineSimilarityEngine(
            norm_tolerance=0
        )