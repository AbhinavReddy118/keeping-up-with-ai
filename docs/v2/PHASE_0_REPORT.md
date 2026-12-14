# Keeping Up With AI V2 — Phase 0 Master Report

**Date:** 2026-12-12
**Workspace:** `/Users/apple/Desktop/Projects/ai_news_digest_v2` (branch `develop/v2` @ `ad6eccb`)
**Status:** Phase 0 Complete (Read-only V1 audit, V1 backup verified, V2 worktree isolated, test & evaluation baselines recorded)

---

## 1. Outstanding Audit Verification Summary

- **Database Reconciliation (`data/news_digest.db`):** `6,561` total articles = `3,446 STORED` + `2,105 UNSTAGED` + `765 FAILED` + `245 NOTIFIED`. Zero duplicate `article_pipeline_state` rows. `PRAGMA integrity_check` = `ok`. `PRAGMA foreign_key_check` found **1 orphaned row** in `article_deliveries` (`rowid = 7`) caused by `retention.py` deleting from `articles` without cleaning child tables.
- **Monitor Runtime:** Recorded `PID 765` is **not running**; no LaunchAgent is loaded. Installed `~/Library/LaunchAgents/com.ai-news-digest.monitor.plist` is identical to `scripts/com.ai-news-digest.monitor.plist` and points to the legacy path `/Users/apple/Desktop/ai_news_digest/monitor.py`. `logs/monitor.stderr.log` confirms it crashed on `2026-10-21` with `sqlite3.OperationalError: unable to open database file`, leaving `monitor_heartbeat.status = 'running'` stale.
- **LLM & Ollama:** V1 `.env` sets `LLM_PROVIDER=ollama`, `LLM_MODEL=qwen3:4b`, `LLM_BASE_URL=http://localhost:11434`. Ollama is installed (`/usr/local/bin/ollama`) and reachable on `localhost:11434` with `qwen3:4b` (2.5 GB, Q4_K_M). Of `765` historical analysis failures, `764` are `LLMProviderUnavailableError` and `1` is `LLMSchemaValidationError`.
- **Notification State Semantics:** `article_deliveries` has `28` `sent`, `220` `skipped`, and `1` `failed` (`249` rows total, including 1 orphan). `NOTIFIED` in `article_pipeline_state` means either delivered (`25`) or skipped (`220`) due to `TELEGRAM_ENABLED=false` (set in `monitor.plist`) or score `< min_score`.
- **Source Failures:** `source_state` records DNS failures (`[Errno 8] nodename nor servname provided`) for `MIT Tech Review AI` (7), `Hacker News AI` (7), and `arXiv CS.AI Papers` (2) on `2026-10-21`.

## 2. Repository & Security Baseline

- **Branches:** `main`, `origin/main`, `develop/v2`, and `feat/v2-reliability` all point to `ad6eccb` (`feat: validate production Telegram delivery`).
- **Credential Audit:** `git ls-files` and `git log --all` show **zero** tracked `.env`, `.db`, `.log`, `.key`, or `.pem` files and **zero** secret pattern matches in Git history. Production `.env` and `data/*.db` are properly ignored by `.gitignore`.

## 3. V1 Protection & V2 Isolation

- **V1 Backup:** Created via Python `sqlite3.Connection.backup()` outside the repo at `/Users/apple/backups/ai_news_digest_v1/news_digest_v1_backup.db` (`23,896,064` bytes, `PRAGMA integrity_check = ok`, `6,561` articles) plus `news_digest_archive_v1_backup.db`.
- **Git Worktree Isolation:** V1 remains untouched on `main` at `/Users/apple/Desktop/Projects/ai_news_digest`. V2 development is isolated on `develop/v2` at `/Users/apple/Desktop/Projects/ai_news_digest_v2` with its own `data/`, `logs/`, and `.env` (`LLM_PROVIDER=mock`, `TELEGRAM_ENABLED=false`).

## 4. Accompanying Phase 0 Deliverables

- [CURRENT_ARCHITECTURE.md](CURRENT_ARCHITECTURE.md) — Current V1 architecture, workflows, and bottlenecks
- [TARGET_ARCHITECTURE.md](TARGET_ARCHITECTURE.md) — Proposed V2 event-centric architecture
- [REPOSITORY_MIGRATION_MAP.md](REPOSITORY_MIGRATION_MAP.md) — Module-by-module mapping and dependency audit
- [TEST_BASELINE.md](TEST_BASELINE.md) — Bounded pytest results (`254 passed`, `6 failed`, `1 timed out` / `261 collected`)
- [BENCHMARK_PLAN.md](BENCHMARK_PLAN.md) — Embedding model comparison, evaluation baseline, and benchmark plan
- [DEPLOYMENT_PLAN.md](DEPLOYMENT_PLAN.md) — Cross-platform portability & HP N150 Ubuntu Server `systemd` plan
- [V2_ROADMAP.md](V2_ROADMAP.md) — Phased implementation plan (Phases 1–7) and learning roadmap
