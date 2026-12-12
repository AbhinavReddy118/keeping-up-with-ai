# Phase 1: Repository Restructuring & Engineering Foundation Report

**Branch:** `develop/v2`
**Worktree:** `/Users/apple/Desktop/Projects/ai_news_digest_v2`
**V1 `main` Commit (Unchanged):** `ad6eccb9b0ae3685da7412ff15d3f7b274e3350e`

## 1. Summary of Changes

Phase 1 reorganized the flat V1 repository into a standard Python `src/` package (`keeping_up_with_ai`) with `pyproject.toml`, repaired all 7 failing/hanging baseline tests, updated all imports and deployment scripts, and verified full regression parity without altering core V1 behavior.

## 2. Before & After Structure

- **Before (V1):** 10+ top-level `.py` modules (`main.py`, `config.py`, `sources.py`, `database.py`, `storage.py`, `retention.py`, `deduplication.py`, `arxiv_selector.py`, `orchestration.py`, `monitor.py`, `audit.py`), 7 `demo_*.py` files at root, flat `tests/`, and `pytest.ini`.
- **After (V2):**
  - `src/keeping_up_with_ai/` (`cli.py`, `config/`, `database/`, `ingestion/`, `processing/`, `llm/`, `ranking/`, `delivery/`, `pipeline/`, `web/`)
  - `tests/unit/` (14 files) and `tests/integration/` (7 files)
  - `examples/` (8 demo scripts), `deploy/macos/` (plists & shell scripts), `scripts/` (`label_dataset.py`), `evaluation/`, `docs/v2/`

## 3. Architectural & Packaging Decisions

- **`src/` Layout (`pyproject.toml`):** Prevents accidental imports from the working directory and forces tests to import the installed `keeping_up_with_ai` package cleanly.
- **Root Resolution (`config/settings.py`):** `_resolve_base_dir()` checks `AI_NEWS_DIGEST_HOME`, then `Path(__file__).resolve().parents[3]` (where `pyproject.toml` lives), then `Path.cwd()`. `DATABASE_PATH` also supports an explicit env override.
- **CLI Entry Points:** Registered `ai-news-digest`, `ai-news-monitor`, and `ai-news-web` in `[project.scripts]`.
- **Zero Behavior Changes:** As required for Phase 1, `monitor.py` and `orchestration.py` were moved intact without unifying them or altering SQLite WAL/FK/retention behavior yet (scheduled for Phase 2+).

## 4. Test Baseline Comparison

| Metric | Phase 0 Baseline | Phase 1 Repaired & Post-Migration |
| :--- | :---: | :---: |
| Collected | 261 | **261** |
| Passed | 254 | **261** |
| Failed | 6 | **0** |
| Timed Out | 1 | **0** |
| Duration | >28s (with timeout) | **8.05s** |

**Repairs Applied:**
- `tests/unit/test_arxiv_selection.py`: Mocked `monitor.poll_due_sources` and passed `MockLLMProvider()` in `test_budget_persists_across_multiple_monitor_cycles` to eliminate live RSS network calls.
- `tests/integration/test_pipeline.py`: Replaced hardcoded `2026-09-07` dates with `datetime.now(timezone.utc) - timedelta(days=1)` so healthy-feed assertions do not age past `STALE_THRESHOLD_DAYS = 90`.
- `tests/unit/test_evaluation_labeling.py`: Added `sampled_db` `tmp_path` fixture seeded across all 10 strata so sampling tests never touch `data/news_digest.db`.
- `tests/unit/test_delivery.py`: Cleared `TELEGRAM_MIN_SCORE` and `TELEGRAM_LIMIT` in `test_telegram_config_from_env_defaults`.
- `tests/integration/test_phase_0_4_evaluation.py`: Updated `prod_files` list to `src/keeping_up_with_ai/...` paths.

## 5. Remaining Technical Debt (Targeted for Phase 2+)

1. `monitor.py` and `orchestration.py` remain separate pipeline runners.
2. SQLite `WAL` mode, `PRAGMA foreign_keys=ON`, and `retention.py` child-table cleanup are not yet implemented.
3. Cross-run/cross-source deduplication and embeddings are not yet implemented.
4. `StarletteDeprecationWarning` (`httpx` / `TestClient`) and `BlockingPortal` deprecation warnings remain from the pinned FastAPI/Starlette versions in `.venv`.
