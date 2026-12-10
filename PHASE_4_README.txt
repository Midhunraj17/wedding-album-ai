WEDDING ALBUM AI — PHASE 4 PACKAGE

Extract this archive into the root of your existing wedding-album-ai repository.
Allow the folder structure to merge. The package replaces the currently empty
backend/services/immediate_clustering.py and adds its tests and guide.

Required new dependencies: NONE. Phase 4 uses NumPy, already installed by Phase 1.

Run from repository root (PowerShell):
  .venv\Scripts\Activate.ps1
  python -m pytest backend/tests/test_immediate_clustering.py -q
  python -m pytest backend/tests -q

Read docs/PHASE_4_GUIDE.md before integrating this in later phases.

Important: this is an in-memory clustering engine. Database persistence is
intentionally deferred to Phase 6. Similarity values are not probabilities.
Calibrate thresholds with labelled wedding-photo data before production use.
