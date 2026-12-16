# Phase 4.3c — Content Quality, Evidence Gate & Transaction Safety

---

## 1. Root Cause of Hacker News `rel = 0.00` Failures (`AUDIT-05`)

1. `hnrss.org` emits summaries containing `Article URL: ... Comments URL: ... Points: ... # Comments: ...` which exceed `100` characters and `15` words.
2. `is_usable_content()` previously returned `True` for these stubs, causing `enrich_article()` to mark them `not_needed` or skip extraction, and `AnalysisWorker` sent raw HN boilerplate to `qwen3:4b`, producing `relevance = 0.00`.
3. Additionally, `AnalysisWorker.process_one()` previously called `enrich_article(aid, conn=conn)` inside `with db_session(self.db_path) as conn:`, holding a SQLite connection during remote HTTP fetches.

---

## 2. Implemented Fixes

1. **Evidence Sufficiency Gate (`src/keeping_up_with_ai/processing/evidence_gate.py`):**
   - `is_metadata_boilerplate()` strips HN boilerplate tokens and URLs to check whether substantive prose remains.
   - `classify_hn_post()` distinguishes `external_link`, `ask_hn`, `show_hn`, and `discussion_only`.
   - `evaluate_evidence_sufficiency()` gates `AnalysisWorker.process_one()` before LLM inference: insufficient articles are preserved in `articles`, transitioned to `STAGE_INSUFFICIENT_CONTENT` (`error_type = 'InsufficientEvidence'`), and never receive false `relevance = 0.00`.
2. **Source-Aware Extraction (`src/keeping_up_with_ai/ingestion/enricher.py`):**
   - Updated `is_usable_content()` to reject `is_metadata_boilerplate()`.
   - Added `toptext` to `content_classes` in `extract_article_text_from_html()` so Ask HN / Show HN original posts extract cleanly without scraping full comment threads.
   - Kept BeautifulSoup (`bs4`) rather than adding Trafilatura to satisfy zero-unnecessary-dependency constraints.
3. **Lock-Free Enrichment (`enrich_article_detached()`):**
   - Reads article row in a short RO session, runs `fetch_webpage_content()` with **no SQLite connection or write lock held**, and commits the result in a short RW transaction.
