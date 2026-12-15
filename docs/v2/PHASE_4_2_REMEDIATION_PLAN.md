# Phase 4.2 Remediation Plan

Execute these items in priority order before starting Phase 5 (Ubuntu Server deployment):

## P0 — Must Complete Before Live Deployment
1. **Re-cluster historical `data/news_digest.db` (`AUDIT-04`):**
   - Take an online `sqlite3` backup first.
   - Run a controlled maintenance script to clear the pre-fix `id=1` (`230`-article) mega-event and re-cluster the `230` existing `article_embeddings` using the newly calibrated `BAAI/bge-small-en-v1.5` thresholds `(0.80, 0.68)` from `AUDIT-01`.
2. **Add Ollama startup/readiness guard (`AUDIT-03`):**
   - Expose Ollama reachability in health checks and ensure `systemd` unit ordering (`After=ollama.service`) so the worker does not burn retries while Ollama is booting.

## P1 — High-Value Quality Improvements
3. **Skip LLM analysis on unenriched aggregator boilerplate (`AUDIT-05`):**
   - When `community_aggregator` (`Hacker News AI`) enrichment fails and only `Article URL / Comments URL` boilerplate remains, avoid wasting `qwen3:4b` inference and ranking slots with `rel=0.00` false negatives (or mark as metadata-only pending retry).
4. **Verify `arXiv CS.AI Papers` empty ingestion window:**
   - Confirm whether `0` persisted articles on 2026-12-15 reflects arXiv's weekend/holiday publishing schedule or an `arxiv_selector` filter edge case.

## P2 — Phase 5 Deployment Preparation
5. **Create & test `deploy/linux/` `systemd` units:**
   - Separate or unified service units for `monitor`, `web` (Uvicorn), and `backup` timer, tested on Ubuntu 24.04 LTS (Intel N150, 16 GB RAM).
6. **Controlled Telegram digest dry-run:**
   - Once `AUDIT-04` re-clustering is verified on the dashboard, run a dry-run of `deliver_event_digest()` before flipping `TELEGRAM_DELIVERY_MODE=digest`.
