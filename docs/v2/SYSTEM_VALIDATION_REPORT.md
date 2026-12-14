# System Validation Report (Phase 3V)

## 1. Database & Foundation Reliability (Stage 2)
- **WAL & Pragmas:** Verified `PRAGMA journal_mode == 'wal'`, `PRAGMA foreign_keys == 1`, `PRAGMA busy_timeout == 5000`.
- **Migrations `001`–`006`:** Idempotent re-application (`apply_migrations` returns `[]` on current schema), `PRAGMA integrity_check == 'ok'`, `PRAGMA foreign_key_check == []`, online `sqlite3.Connection.backup()` verified.
- **Lease Renewal & Fencing:** `renew_analysis_lease()` extends active `ANALYZING` leases for matching `worker_id` (`True`) and rejects stale workers (`False`).

## 2. Ingestion & Deduplication Scaling (Stage 3)
Measured via `evaluation/phase_3v/validate_stages_2_to_5.py` on MacBook macOS ARM64:
- `n = 1,000`: candidate blocking `1.69 ms`, exact indexed SQLite lookup `0.0017 ms/query`
- `n = 10,000`: candidate blocking `54.09 ms`, exact indexed SQLite lookup `0.0043 ms/query`
- `n = 50,000`: candidate blocking `87.92 ms`, exact indexed SQLite lookup `0.0049 ms/query`

## 3. Semantic Clustering & Arrival-Order Sensitivity (Stage 4)
- **`BAAI/bge-small-en-v1.5`** (`th=0.80`): Dev F1 `0.9818` (`ARI=0.9810`), Held-out F1 `1.0000` (`ARI=1.0000`), median `7.61 ms/article`.
- **Arrival-order sensitivity (Phase 3A held-out, 26 articles / 12 events):** `12` events in chronological order vs `12` events in reversed order (`event_count_delta = 0`).

## 4. Relevance Classification & Human Review Readiness (Stage 5)
- Exported **219 prediction-blind real RSS rows** to `evaluation/phase_3v/datasets/human_review_sheet.csv` (`label_provenance="pending_independent_human_review"`).
- `RELEVANCE_CLASSIFICATION_ENABLED=false` and `RELEVANCE_SHADOW_MODE=true` remain active until human review completes.

## 5. Sustained Pipeline & Regression Suite (Stage 7)
- `tests/integration/test_phase_3v_sustained.py`: 20 unique + 5 duplicate articles -> dedup (`20` inserted) -> cluster (`20`) -> relevance shadow (`20`) -> lease renewal & crash recovery -> worker drain (`20 ANALYZED`) -> ranking (`20`) -> disabled delivery (`20 disabled, 0 sent`) -> `PRAGMA integrity_check == 'ok'`.
- Full test suite: **`306 passed, 2 warnings in 13.37s`**.
