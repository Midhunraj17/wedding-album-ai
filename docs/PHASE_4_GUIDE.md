# Phase 4 — Immediate Face Clustering

## Scope

Phase 4 adds an in-memory, incremental clustering layer on top of the normalized
ArcFace embeddings delivered by Phase 3. It does not change face detection,
recognition, SQLite persistence, or the frontend. Persistence and API integration
remain in later phases.

## Subphases

| Task | Deliverable | Included implementation |
|---|---|---|
| 4.1 | Clustering domain models and validated configuration | `ClusteringConfig`, cluster/assignment/result dataclasses, enums |
| 4.2 | Cluster candidate scoring | Model/dimension checks; representative + top-exemplar similarity scoring |
| 4.3 | Incremental assignment and cluster creation | `assign()`; stable UUID cluster IDs; deterministic candidate ranking |
| 4.4 | Representative and exemplar management | Immutable representative anchor; bounded, quality-ranked exemplars |
| 4.5 | Ambiguous and low-quality face handling | Explicit review state and review queue; threshold + margin checks |
| 4.6 | Anti-drift and cluster integrity | No centroid averaging; representative never moves; strict embedding validation |
| 4.7 | Sequential batch processing and accounting | `assign_many()`, face-ID uniqueness, summary counters, reset |
| 4.8 | Automated regression suite | `backend/tests/test_immediate_clustering.py` |

## Installation and test

Run from the repository root in PowerShell:

```powershell
.
.venv\Scripts\Activate.ps1
python -m pytest backend/tests/test_immediate_clustering.py -q
```

The module uses NumPy, which is already in Phase 1 dependencies. No new package
is required. To run the complete backend test suite:

```powershell
python -m pytest backend/tests -q
```

## Minimal usage

```python
from backend.services.embedding_normalizer import EmbeddingNormalizer
from backend.services.immediate_clustering import ImmediateFaceClusterer

# `raw_embedding` must be a Phase 3 FaceEmbedding instance.
normalized = EmbeddingNormalizer().normalize(raw_embedding)
clusterer = ImmediateFaceClusterer()
assignment = clusterer.assign(normalized, face_id="photo-001-face-0001")
print(assignment.status, assignment.cluster_id)
print(clusterer.summary)
```

`assign_many(embeddings, face_ids)` processes items in the supplied order. It
validates the entire batch before mutating state. The clusterer is thread-safe
for individual operations, but batch order is intentionally sequential.

## Default decision policy

- Confidence below `0.55`: review, never create or join a cluster automatically.
- Similarity below `0.42`: create a new cluster (provided confidence is sufficient).
- Similarity from `0.42` to below `0.58`: review.
- Similarity at least `0.58`: assign only when the best candidate exceeds the
  second-best candidate by at least `0.07`; otherwise review.
- Candidate scores combine a permanent representative anchor and the best
  exemplar scores. They are not calibrated probabilities.

These are conservative starting thresholds, not universal ArcFace constants.
They must be calibrated against a labelled wedding-photo validation set before
production use. A false split is generally recoverable by later global merging;
a false merge can contaminate a person's gallery, so ambiguous cases are held
for review.

## Important engineering decisions

1. **No centroid drift:** the first accepted embedding is the immutable anchor.
   The cluster does not use an unrestricted moving centroid.
2. **Bounded memory:** at most five exemplar embeddings per cluster by default.
3. **Model isolation:** embeddings from different model names are never compared.
4. **Review is a first-class result:** callers must preserve and surface review
   items; do not silently discard them.
5. **In-memory only:** this phase does not write SQLite rows. Phase 6 should
   persist cluster IDs, face-to-cluster assignments, representatives, exemplars,
   timestamps, and review status transactionally.
6. **No identity certainty:** cosine similarity is only a ranking signal.

## Phase 4 file manifest

- `backend/services/immediate_clustering.py` — complete implementation replacing
  the existing empty placeholder.
- `backend/tests/test_immediate_clustering.py` — unit/regression tests.
- `docs/PHASE_4_GUIDE.md` — installation, use, policy, and integration notes.

No changes to existing Phase 1–3 files and no dependency additions are required.
