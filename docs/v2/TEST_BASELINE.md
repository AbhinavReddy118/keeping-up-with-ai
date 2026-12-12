# Phase 0 Test Baseline

**Environment:** Isolated V2 worktree (`/Users/apple/Desktop/Projects/ai_news_digest_v2`), `LLM_PROVIDER=mock`, `TELEGRAM_ENABLED=false`, empty `data/` DB.
**Runner:** `../ai_news_digest/.venv/bin/python -m pytest` (Python `3.11.15`, `pytest 9.1.1`).

## 1. Summary Metrics

- **Total Tests Collected:** **261** (across 20 files in `tests/`)
- **Passed:** **254** (235 across 17 passing files + 19 of 20 in `tests/test_arxiv_selection.py`)
- **Failed:** **6** (4 in `tests/test_pipeline.py`, 2 in `tests/test_evaluation_labeling.py`)
- **Timed Out (> 5s / > 20s):** **1** (`tests/test_arxiv_selection.py::test_budget_persists_across_multiple_monitor_cycles`)
- **Skipped:** **0**

## 2. Per-File Breakdown

| Test File | Result | Notes |
| :--- | :--- | :--- |
| `tests/test_arxiv_selection.py` | **19 passed, 1 timed out** | `test_budget_persists_across_multiple_monitor_cycles` hung (>5s) |
| `tests/test_audit.py` | 6 passed | `0.14s` |
| `tests/test_batch_analysis.py` | 19 passed | `0.28s` |
| `tests/test_continuous_monitor.py` | 17 passed | `3.21s` (2 warnings) |
| `tests/test_database.py` | 1 passed | `0.10s` |
| `tests/test_deduplication.py` | 12 passed | `0.10s` |
| `tests/test_delivery.py` | 26 passed | `0.21s` |
| `tests/test_enrichment.py` | 13 passed | `0.33s` |
| `tests/test_evaluation_labeling.py` | **6 passed, 2 failed** | Empty worktree DB failure |
| `tests/test_llm.py` | 38 passed | `0.23s` |
| `tests/test_normalization.py` | 11 passed | `0.19s` |
| `tests/test_orchestration.py` | 13 passed | `0.26s` |
| `tests/test_phase_0_3_evaluation.py` | 5 passed | `1.25s` |
| `tests/test_phase_0_4_evaluation.py` | 9 passed | `0.59s` |
| `tests/test_pipeline.py` | **7 passed, 4 failed** | Stale fixture date (`2026-09-07`) > 90 days |
| `tests/test_ranking.py` | 12 passed | `0.11s` |
| `tests/test_retention.py` | 8 passed | `0.13s` |
| `tests/test_rss_reader.py` | 5 passed | `0.15s` |
| `tests/test_sources.py` | 7 passed | `0.09s` |
| `tests/test_storage.py` | 5 passed | `0.09s` |
| `tests/test_web.py` | 15 passed | `0.40s` (2 warnings) |

## 3. Root Causes of Failures & Hang

1. **Hanging Test (`test_budget_persists_across_multiple_monitor_cycles` in `tests/test_arxiv_selection.py:300`):**
   - **Cause:** `ContinuousMonitor(db_path=temp_db, arxiv_daily_budget=5)` initializes `source_state.next_due_at = CURRENT_TIMESTAMP`, and `monitor.step(force_poll=False)` is called **without mocking `poll_due_sources()` or `fetch_rss_feed_conditional()`**. This triggers live HTTP requests to all 7 external RSS feeds (15s timeout each).
   - **Classification:** Test isolation bug (missing network mock).
2. **4 Failures in `tests/test_pipeline.py`:**
   - **Cause:** Fixtures use hardcoded publication dates (`2026-09-07T10:00:00Z`). As of `2026-12-12`, those entries are 96 days old, exceeding `STALE_THRESHOLD_DAYS = 90` in `ingestion/health.py:10`, so `evaluate_source_health()` returns `WARNING` instead of `HEALTHY`.
   - **Classification:** Time-dependent test fixture bug (not an application bug).
3. **2 Failures in `tests/test_evaluation_labeling.py` (`test_sampling_determinism`, `test_sampling_schema_integrity`):**
   - **Cause:** `evaluation/sampling.py` queries the default `data/news_digest.db` directly, which is empty in the fresh V2 worktree.
   - **Classification:** Test isolation bug (relies on production DB instead of a seeded `tmp_path` fixture).
4. **Warnings:** `StarletteDeprecationWarning` (`httpx` / `starlette.testclient`) and `anyio.abc.BlockingPortal` deprecation warning in `test_web.py` / `test_continuous_monitor.py`.
