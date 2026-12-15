# Event Intelligence Audit

---

## 1. Observed Production-DB Anomaly (`AUDIT-01` — CRITICAL)

In `data/news_digest.db`, inspection of `article_embeddings`, `events`, and `event_analysis` revealed:
- `article_embeddings`: `230` rows (`BAAI/bge-small-en-v1.5`, `main`).
- `events`: **1 single active mega-event** (`id=1`):
  - `canonical_title`: `"OpenAI and NORAD bring more holiday magic to “NORAD Tracks Santa”"`
  - `article_count`: `230`
  - `source_count`: `1`
  - `status`: `'active'`
- `event_analysis`: `1` completed analysis (`stage='COMPLETED'`, `importance_score=0.42`).

### Root Cause
`events/clustering.py` previously defaulted to global cosine similarity thresholds `(0.62, 0.50)` calibrated for `MiniLM` / `mock` vectors. `BAAI/bge-small-en-v1.5` produces a compressed, higher baseline cosine similarity distribution across unrelated English tech/AI prose, causing every subsequent embedded article to exceed `0.50`/`0.62` against the running centroid of `event id=1` and collapse into a single cluster.

### Code Fix Applied (`d3f87b4`)
Added `default_thresholds_for_model()` in `src/keeping_up_with_ai/events/clustering.py`:
- `BAAI/bge-*` -> `(0.80, 0.68)` (join / merge)
- `e5-*` -> `(0.76, 0.64)`
- `MiniLM` -> `(0.62, 0.50)`
- `mock` / `tfidf` -> `(0.52, 0.42)`

Verified with dedicated unit regression tests in `tests/unit/test_phase_4_2_audit_fixes.py` and in the controlled E2E trace (`event_ids: [1, 2]`, `same_event: false`).

### Remaining Remediation (`AUDIT-04`)
Per non-destructive audit rules, the historical `id=1` mega-event in `data/news_digest.db` was **not** deleted or backfilled. Before Phase 5 production launch, a controlled one-time re-clustering maintenance command must reset and re-cluster the `230` embedded articles using the calibrated `(0.80, 0.68)` BGE thresholds.
