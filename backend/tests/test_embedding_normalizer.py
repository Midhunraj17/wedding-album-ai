import numpy as np
import pytest

from backend.services.recognizer import (
    FaceEmbedding,
    FaceEmbeddingBatch,
)

from backend.services.embedding_normalizer import (
    EmbeddingNormalizer,
    EmbeddingNormalizationError,
)


def create_embedding(
    vector=None,
    dimension=512,
    model_name="arcface_r100",
    confidence=0.95,
):

    if vector is None:

        vector = np.random.default_rng(42).normal(
            size=dimension
        ).astype(np.float32)

    return FaceEmbedding(
        vector=vector,
        dimension=dimension,
        model_name=model_name,
        confidence=confidence,
        source_bbox=(10.0, 20.0, 100.0, 110.0),
    )


@pytest.fixture
def normalizer():

    return EmbeddingNormalizer()


def test_normalizes_embedding_to_unit_length(normalizer):

    embedding = create_embedding()

    result = normalizer.normalize(
        embedding
    )

    norm = np.linalg.norm(
        result.vector
    )

    assert np.isclose(
        norm,
        1.0,
        atol=1e-6,
    )


def test_output_dimension_is_preserved(normalizer):

    result = normalizer.normalize(
        create_embedding()
    )

    assert result.vector.shape == (512,)

    assert result.dimension == 512


def test_output_dtype_is_float32(normalizer):

    result = normalizer.normalize(
        create_embedding()
    )

    assert result.vector.dtype == np.float32


def test_output_is_contiguous(normalizer):

    result = normalizer.normalize(
        create_embedding()
    )

    assert result.vector.flags["C_CONTIGUOUS"]


def test_output_contains_finite_values(normalizer):

    result = normalizer.normalize(
        create_embedding()
    )

    assert np.isfinite(result.vector).all()


def test_original_embedding_is_not_modified(normalizer):

    embedding = create_embedding()

    original = embedding.vector.copy()

    normalizer.normalize(
        embedding
    )

    np.testing.assert_array_equal(
        embedding.vector,
        original,
    )


def test_original_norm_is_preserved_in_metadata(normalizer):

    embedding = create_embedding()

    expected_norm = float(
        np.linalg.norm(
            embedding.vector.astype(np.float64)
        )
    )

    result = normalizer.normalize(
        embedding
    )

    assert np.isclose(
        result.original_norm,
        expected_norm,
        atol=1e-6,
    )


def test_normalized_norm_is_recorded(normalizer):

    result = normalizer.normalize(
        create_embedding()
    )

    assert np.isclose(
        result.normalized_norm,
        1.0,
        atol=1e-6,
    )


def test_normalization_preserves_direction(normalizer):

    embedding = create_embedding()

    result = normalizer.normalize(
        embedding
    )

    cosine = np.dot(
        embedding.vector.astype(np.float64),
        result.vector.astype(np.float64),
    ) / (
        np.linalg.norm(embedding.vector.astype(np.float64))
        * np.linalg.norm(result.vector.astype(np.float64))
    )

    assert np.isclose(
        cosine,
        1.0,
        atol=1e-6,
    )


def test_normalization_preserves_metadata(normalizer):

    embedding = create_embedding()

    result = normalizer.normalize(
        embedding
    )

    assert result.model_name == embedding.model_name

    assert result.confidence == embedding.confidence

    assert result.source_bbox == embedding.source_bbox


def test_zero_vector_raises_error(normalizer):

    embedding = create_embedding(
        vector=np.zeros(
            512,
            dtype=np.float32,
        )
    )

    with pytest.raises(EmbeddingNormalizationError):
        normalizer.normalize(embedding)


def test_near_zero_vector_raises_error(normalizer):

    embedding = create_embedding(
        vector=np.full(
            512,
            1e-15,
            dtype=np.float32,
        )
    )

    with pytest.raises(EmbeddingNormalizationError):
        normalizer.normalize(embedding)


def test_nan_embedding_raises_error(normalizer):

    vector = np.ones(
        512,
        dtype=np.float32,
    )

    vector[10] = np.nan

    embedding = create_embedding(
        vector=vector
    )

    with pytest.raises(EmbeddingNormalizationError):
        normalizer.normalize(embedding)


def test_infinite_embedding_raises_error(normalizer):

    vector = np.ones(
        512,
        dtype=np.float32,
    )

    vector[10] = np.inf

    embedding = create_embedding(
        vector=vector
    )

    with pytest.raises(EmbeddingNormalizationError):
        normalizer.normalize(embedding)


def test_wrong_dimension_raises_error(normalizer):

    embedding = create_embedding(
        vector=np.ones(
            256,
            dtype=np.float32,
        ),
        dimension=256,
    )

    with pytest.raises(EmbeddingNormalizationError):
        normalizer.normalize(embedding)


def test_wrong_dtype_raises_error(normalizer):

    embedding = create_embedding(
        vector=np.ones(
            512,
            dtype=np.float64,
        )
    )

    with pytest.raises(EmbeddingNormalizationError):
        normalizer.normalize(embedding)


def test_two_dimensional_vector_raises_error(normalizer):

    embedding = create_embedding(
        vector=np.ones(
            (1, 512),
            dtype=np.float32,
        )
    )

    with pytest.raises(EmbeddingNormalizationError):
        normalizer.normalize(embedding)


def test_invalid_confidence_raises_error():

    normalizer = EmbeddingNormalizer()

    embedding = create_embedding(
        confidence=1.5
    )

    with pytest.raises(EmbeddingNormalizationError):
        normalizer.normalize(embedding)


def test_invalid_model_name_raises_error():

    normalizer = EmbeddingNormalizer()

    embedding = create_embedding(
        model_name=""
    )

    with pytest.raises(EmbeddingNormalizationError):
        normalizer.normalize(embedding)


def test_batch_normalization(normalizer):

    embeddings = [
        create_embedding(),
        create_embedding(),
        create_embedding(),
    ]

    result = normalizer.normalize_many(
        embeddings
    )

    assert result.count == 3

    assert len(result.embeddings) == 3

    assert result.dimension == 512

    for embedding in result.embeddings:

        assert np.isclose(
            np.linalg.norm(embedding.vector),
            1.0,
            atol=1e-6,
        )


def test_batch_preserves_model_name(normalizer):

    embeddings = [
        create_embedding(),
        create_embedding(),
    ]

    result = normalizer.normalize_many(
        embeddings
    )

    assert result.model_name == "arcface_r100"


def test_batch_normalizes_face_embedding_batch(normalizer):

    embeddings = (
        create_embedding(),
        create_embedding(),
    )

    batch = FaceEmbeddingBatch(
        embeddings=embeddings,
        count=2,
        dimension=512,
        model_name="arcface_r100",
    )

    result = normalizer.normalize_many(
        batch
    )

    assert result.count == 2

    assert result.dimension == 512

    for embedding in result.embeddings:

        assert np.isclose(
            np.linalg.norm(embedding.vector),
            1.0,
            atol=1e-6,
        )


def test_empty_batch_raises_error(normalizer):

    with pytest.raises(EmbeddingNormalizationError):
        normalizer.normalize_many([])


def test_inconsistent_model_names_raise_error(normalizer):

    embeddings = [
        create_embedding(
            model_name="arcface_r100"
        ),
        create_embedding(
            model_name="another_model"
        ),
    ]

    with pytest.raises(EmbeddingNormalizationError):
        normalizer.normalize_many(embeddings)


def test_invalid_batch_count_raises_error(normalizer):

    embeddings = (
        create_embedding(),
        create_embedding(),
    )

    batch = FaceEmbeddingBatch(
        embeddings=embeddings,
        count=5,
        dimension=512,
        model_name="arcface_r100",
    )

    with pytest.raises(EmbeddingNormalizationError):
        normalizer.normalize_many(batch)


def test_invalid_batch_dimension_raises_error(normalizer):

    embeddings = (
        create_embedding(),
    )

    batch = FaceEmbeddingBatch(
        embeddings=embeddings,
        count=1,
        dimension=256,
        model_name="arcface_r100",
    )

    with pytest.raises(EmbeddingNormalizationError):
        normalizer.normalize_many(batch)


def test_invalid_epsilon_raises_error():

    with pytest.raises(ValueError):
        EmbeddingNormalizer(
            epsilon=0
        )


def test_invalid_embedding_dimension_raises_error():

    with pytest.raises(ValueError):
        EmbeddingNormalizer(
            embedding_dimension=0
        )