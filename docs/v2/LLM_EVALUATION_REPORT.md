# LLM Evaluation & Router Benchmark Report (Phase 3C)

## 1. Live Cloud & Local Inference Status
- **Live Cloud Inference Evaluation:** **BLOCKED** (no live cloud API keys configured; no unapproved live cloud API calls executed).
- **Offline Router & Infrastructure Benchmark (`evaluation/phase_3c/benchmark_router.py`, MacBook macOS ARM64):**
  - Routing selection (`100` calls): `56.39 ms` total (**`0.5639 ms/call`**)
  - SQLite atomic quota reserve + reconcile (`100` calls): `105.89 ms` total (**`1.0589 ms/call`**)
  - Inference cache miss (Mock adapter + SQLite write): **`3.75 ms`**
  - Inference cache hit (average over 50 calls): **`1.393 ms`**

## 2. Provisional Article Review (`evaluation/phase_3c/datasets/provisional_reviewed_batch.jsonl`)
- Incorporated all `25` AI-assisted provisional reviews (`review_provenance="ai_assisted_headline_review_pending_human"`, `human_confirmed_label=null`): `21` `RELEVANT`, `4` `UNCERTAIN`, `0` `IRRELEVANT`.
- `13` of `25` items had been incorrectly excluded by the weak keyword heuristic (`heuristic_relevant=0`), confirming why `RELEVANCE_SHADOW_MODE=true` must remain active until human review.
