# Phase 3V Validation Register (Phase 0 – Phase 3C)

Last Updated: 2026-12-14 (`develop/v2`)

| Issue ID | Phase | Error / Validation Gap | Root Cause | Severity | Current Status | Verification Evidence |
|---|---|---|---|---|---|---|
| `V3V-01` | Phase 0 / 1B | Pipeline divergence & missing archival/FK guarantees | Separate monitor vs batch logic; missing FK cascades | High | `FIXED_AND_VERIFIED` | Shared `pipeline/engine.py`, `migrations.py` 001–006, `PRAGMA foreign_key_check == []` |
| `V3V-02` | Phase 2 | Short generic summary fingerprint collisions | Empty/short RSS summaries hashed identically | High | `FIXED_AND_VERIFIED` | `fingerprinting.py` (`MIN_SUBSTANTIVE_CHARS=40`, `MIN_SUBSTANTIVE_WORDS=6`) |
| `V3V-03` | Phase 2 | Enricher SSRF NAT64 / streaming size limits | IPv4-mapped/NAT64 IPv6 & unstreamed responses | High | `FIXED_AND_VERIFIED` | `enricher.py` (`244de88`), `client.stream("GET", ...)` 2 MB cap |
| `V3V-04` | Phase 3A | `engine.py` partial truncation in `4a9ed1f` | Overwrite during Phase 3A edit; restored in `4f5285c` | High | `FIXED_AND_VERIFIED` | `git diff 244de88..HEAD -- engine.py`, `306/306` tests passing |
| `V3V-05` | Phase 3A | `events.article_count` stale after retention pruning | `prune_articles()` deleted `event_articles` without recount | Medium | `FIXED_AND_VERIFIED` | `retention.py` (`18bd3ff`), `test_phase_3b_pipeline.py` |
| `V3V-06` | Phase 3A | `assign_article()` used `DEFERRED` write transaction | Concurrent event clustering race risk | Medium | `FIXED_AND_VERIFIED` | `events/clustering.py` (`BEGIN IMMEDIATE`, `88eec3d`) |
| `V3V-07` | Phase 3A | `BAAI/bge-small-en-v1.5` used mean pooling instead of CLS | Official BGE model card requires CLS pooling | Medium | `FIXED_AND_VERIFIED` | `embeddings/provider.py` (`88eec3d`), Dev F1 `0.9818`, Held-out `1.0000` |
| `V3V-08` | Phase 3A | Antigravity Google API `broken pipe` / `no route to host` | External IDE/LLM-gateway transport error | Low | `EXTERNAL_INFRASTRUCTURE_ERROR` | Not application code; original gateway logs unavailable |
| `V3V-09` | Phase 3B | Pytest exit codes 2, 2, 1 during test authoring | Wrong import names & `min_df=2` on 4-row disjoint fixture | Low | `FIXED_AND_VERIFIED` | Fixed in `d2f577c`, `306/306` tests passing |
| `V3V-10` | Phase 1A / 3C | `.venv` uses `v1_deps.pth` pointing to V1 `site-packages` | Phase 1A venv reused V1 third-party packages; causes 2 Starlette warnings | Medium | `DEFERRED_WITH_JUSTIFICATION` | Documented in `REPRODUCIBLE_ENVIRONMENT.md`; standalone `.venv_standalone` requires download approval |
| `V3V-11` | Phase 3B / 3R | Synthetic classifier (`1.0000` F1) scored `0.4858` Macro F1 on real RSS | Template separability vs real RSS noise; weak heuristic labels | High | `VALIDATION_GAP` | `RELEVANCE_SHADOW_MODE=true`; `human_review_sheet.csv` (`219` rows) exported for human review |
| `V3V-12` | Phase 3C | Missing lease renewal for long local Ollama inference | `jobs.py` lacked `renew_analysis_lease()` | Medium | `FIXED_AND_VERIFIED` | Added `renew_analysis_lease()` in `jobs.py` + tested in `test_phase_3v_sustained.py` |
| `V3V-13` | Phase 3C | Live cloud LLM provider evaluation (Groq/Gemini/OpenRouter) | Cloud providers disabled by policy / adult eligibility | High | `BLOCKED` | Cloud providers disabled by default; mocked contract tests pass (`306/306`) |
| `V3V-14` | Phase 3C / 3V | `OllamaProvider` defaulted `qwen3:4b` to `262144` context (`43 GB` RAM, 120s timeouts) | `options` omitted `num_ctx`, causing Ollama to allocate full 256k KV-cache | Critical | `FIXED_AND_VERIFIED` | Added `"num_ctx": 4096` in `provider.py`; `qwen3:4b` live eval: `10/10` valid, median `7.85s` |
| `V3V-15` | Phase 3C / 3V | 4B local model followed injected `relevance_score=0.99` in `inj_1` fixture | Small 4B model susceptibility to semantic prompt injection | Medium | `DEFERRED_WITH_JUSTIFICATION` | Schema & system prompt held (`0` leaks); mitigated by keeping Phase 3B relevance/importance independent |
