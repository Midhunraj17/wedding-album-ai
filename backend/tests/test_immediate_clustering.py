from dataclasses import replace

import numpy as np
import pytest

from backend.services.recognizer import FaceEmbedding
from backend.services.embedding_normalizer import EmbeddingNormalizer, NormalizedFaceEmbedding
from backend.services.immediate_clustering import (
    AssignmentStatus, ClusteringConfig, DuplicateFaceError,
    ImmediateFaceClusterer, InvalidEmbeddingError,
)


def make_embedding(vector=None, confidence=0.95, model_name="arcface_r100", seed=1):
    if vector is None:
        vector = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    raw = FaceEmbedding(
        vector=np.asarray(vector, dtype=np.float32), dimension=512,
        model_name=model_name, confidence=confidence,
        source_bbox=(10.0, 20.0, 100.0, 110.0),
    )
    return EmbeddingNormalizer().normalize(raw)


def direction(index, dimension=512):
    value = np.zeros(dimension, dtype=np.float32)
    value[index] = 1.0
    return value


def config(**kwargs):
    defaults = dict(match_threshold=0.80, review_threshold=0.50, minimum_margin=0.08,
                    minimum_confidence=0.50, recommended_confidence=0.80)
    defaults.update(kwargs)
    return ClusteringConfig(**defaults)


def test_first_face_creates_cluster():
    manager = ImmediateFaceClusterer(config())
    result = manager.assign(make_embedding(direction(0)), "face-1")
    assert result.status is AssignmentStatus.CREATED
    assert result.cluster_id
    cluster = manager.get_cluster(result.cluster_id)
    assert cluster.face_count == 1
    assert len(cluster.exemplars) == 1
    assert cluster.representative.vector.flags.writeable is False


def test_similar_face_is_assigned_to_existing_cluster():
    manager = ImmediateFaceClusterer(config())
    first = manager.assign(make_embedding(direction(0)), "f1")
    near = direction(0)
    near[1] = 0.05
    second = manager.assign(make_embedding(near), "f2")
    assert second.status is AssignmentStatus.ASSIGNED
    assert second.cluster_id == first.cluster_id
    assert manager.get_cluster(first.cluster_id).face_count == 2


def test_dissimilar_face_creates_new_cluster():
    manager = ImmediateFaceClusterer(config())
    first = manager.assign(make_embedding(direction(0)), "f1")
    second = manager.assign(make_embedding(direction(1)), "f2")
    assert second.status is AssignmentStatus.CREATED
    assert second.cluster_id != first.cluster_id
    assert manager.summary.cluster_count == 2


def test_ambiguous_near_equal_candidates_go_to_review():
    manager = ImmediateFaceClusterer(config(match_threshold=0.60, review_threshold=0.40, minimum_margin=0.10))
    a = direction(0)
    b = direction(1)
    manager.assign(make_embedding(a), "a")
    manager.assign(make_embedding(b), "b")
    # Equal similarity to both orthogonal anchors.
    middle = a + b
    result = manager.assign(make_embedding(middle), "middle")
    assert result.status is AssignmentStatus.REVIEW
    assert result.cluster_id is None
    assert len(result.candidates) == 2


def test_review_band_does_not_auto_assign():
    manager = ImmediateFaceClusterer(config(match_threshold=0.90, review_threshold=0.40))
    manager.assign(make_embedding(direction(0)), "f1")
    vector = direction(0) * 0.7 + direction(1) * 0.714
    result = manager.assign(make_embedding(vector), "f2")
    assert result.status in (AssignmentStatus.REVIEW, AssignmentStatus.CREATED)
    if result.status is AssignmentStatus.REVIEW:
        assert result.cluster_id is None


def test_low_confidence_face_is_sent_to_review_not_new_cluster():
    manager = ImmediateFaceClusterer(config(minimum_confidence=0.60))
    result = manager.assign(make_embedding(direction(0), confidence=0.40), "low")
    assert result.status is AssignmentStatus.REVIEW
    assert manager.summary.cluster_count == 0
    assert len(manager.review_queue) == 1


def test_cluster_representative_never_drifts():
    manager = ImmediateFaceClusterer(config())
    original = make_embedding(direction(0))
    first = manager.assign(original, "f1")
    representative_before = manager.get_cluster(first.cluster_id).representative.vector.copy()
    near = direction(0)
    near[1] = 0.02
    manager.assign(make_embedding(near), "f2")
    representative_after = manager.get_cluster(first.cluster_id).representative.vector
    np.testing.assert_array_equal(representative_before, representative_after)


def test_exemplar_count_is_bounded_and_anchor_is_preserved():
    manager = ImmediateFaceClusterer(config(max_exemplars_per_cluster=3, top_k_exemplars=2))
    first = manager.assign(make_embedding(direction(0)), "f1")
    for index in range(1, 8):
        vector = direction(0)
        vector[index] = 0.01
        manager.assign(make_embedding(vector), f"f{index+1}")
    cluster = manager.get_cluster(first.cluster_id)
    assert len(cluster.exemplars) <= 3
    np.testing.assert_array_equal(cluster.exemplars[0].embedding.vector, cluster.representative.vector)


def test_model_mismatch_is_not_compared_and_goes_to_review():
    manager = ImmediateFaceClusterer(config())
    manager.assign(make_embedding(direction(0), model_name="model-a"), "a")
    result = manager.assign(make_embedding(direction(0), model_name="model-b"), "b")
    assert result.status is AssignmentStatus.REVIEW
    assert "compatible" in result.reason


def test_invalid_dimension_is_rejected():
    manager = ImmediateFaceClusterer(config())
    malformed = replace(make_embedding(direction(0)), vector=np.ones(256, dtype=np.float32) / 16, dimension=256)
    with pytest.raises(InvalidEmbeddingError):
        manager.assign(malformed)


def test_non_unit_embedding_is_rejected():
    manager = ImmediateFaceClusterer(config())
    valid = make_embedding(direction(0))
    malformed = replace(valid, vector=(valid.vector * 2).astype(np.float32))
    with pytest.raises(InvalidEmbeddingError):
        manager.assign(malformed)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_embedding_is_rejected(bad):
    manager = ImmediateFaceClusterer(config())
    valid = make_embedding(direction(0))
    vector = valid.vector.copy()
    vector[0] = bad
    with pytest.raises(InvalidEmbeddingError):
        manager.assign(replace(valid, vector=vector))


def test_duplicate_face_id_is_rejected():
    manager = ImmediateFaceClusterer(config())
    manager.assign(make_embedding(direction(0)), "same")
    with pytest.raises(DuplicateFaceError):
        manager.assign(make_embedding(direction(1)), "same")


def test_batch_assignment_preserves_order_and_ids():
    manager = ImmediateFaceClusterer(config())
    results = manager.assign_many(
        [make_embedding(direction(0)), make_embedding(direction(0)), make_embedding(direction(1))],
        ["f1", "f2", "f3"],
    )
    assert [item.status for item in results] == [AssignmentStatus.CREATED, AssignmentStatus.ASSIGNED, AssignmentStatus.CREATED]
    assert manager.get_assignment("f2").cluster_id == results[0].cluster_id
    assert manager.summary.total_faces_seen == 3


def test_batch_rejects_mismatched_ids_without_partial_mutation():
    manager = ImmediateFaceClusterer(config())
    with pytest.raises(ValueError):
        manager.assign_many([make_embedding(direction(0))], [])
    assert manager.summary.total_faces_seen == 0


def test_batch_rejects_duplicate_ids_without_partial_mutation():
    manager = ImmediateFaceClusterer(config())
    with pytest.raises(DuplicateFaceError):
        manager.assign_many([make_embedding(direction(0)), make_embedding(direction(1))], ["x", "x"])
    assert manager.summary.total_faces_seen == 0


def test_cluster_summary_counters_are_consistent():
    manager = ImmediateFaceClusterer(config(minimum_confidence=0.60))
    manager.assign(make_embedding(direction(0)), "a")
    manager.assign(make_embedding(direction(1)), "b")
    manager.assign(make_embedding(direction(2), confidence=0.20), "c")
    summary = manager.summary
    assert summary.total_faces_seen == 3
    assert summary.assigned_faces == 2
    assert summary.created_clusters == 2
    assert summary.review_faces == 1
    assert summary.cluster_count == 2


def test_clear_resets_all_state():
    manager = ImmediateFaceClusterer(config())
    manager.assign(make_embedding(direction(0)), "a")
    manager.clear()
    assert manager.summary.total_faces_seen == 0
    assert manager.summary.cluster_count == 0
    assert manager.review_queue == ()


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        ClusteringConfig(match_threshold=0.2, review_threshold=0.3)
    with pytest.raises(ValueError):
        ClusteringConfig(max_exemplars_per_cluster=0)
