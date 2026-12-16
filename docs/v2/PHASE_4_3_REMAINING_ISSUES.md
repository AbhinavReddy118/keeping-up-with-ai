# Phase 4.3 — Remaining Issues & Owner Actions

| ID | Priority | Status | Description & Required Action |
| --- | --- | --- | --- |
| `P43-01` | **P0** | **Awaiting Owner Approval** | **Promote historical re-clustering to `data/news_digest.db`:** Isolated preview (`reclustered_preview.db`) reduced `1` mega-event (`230` articles) to `218` events (largest `7`, cohesion `0.7954`, `0` lost articles). Needs explicit owner sign-off to promote. |
| `P43-02` | **P0** | **Pending Owner Review** | **Independent human labeling:** `evaluation/phase_4_3/datasets/event_pair_review.csv` (`240` pairs) has blank `human_same_event` fields. Real-world BGE precision/recall cannot be finalized until reviewed. |
| `P43-03` | **P1** | **Open** | **Historical `60` `RETRY_WAIT` & HN `not_needed` rows:** Existing `60` `RETRY_WAIT` rows from pre-4.3b Ollama outages and pre-4.3c HN boilerplate rows remain in `data/news_digest.db` untouched per non-destructive audit rules. |
| `P43-04` | **P1** | **Open** | **`arXiv CS.AI Papers` zero-row window:** `arXiv CS.AI Papers` recorded `0` persisted articles on `2026-12-15` despite `consecutive_failures = 0`; verify feed content on a weekday publishing cycle. |
| `P43-05` | **P2** | **Deferred to Phase 5** | **Ubuntu Server `systemd` units & Ollama ordering:** Author `deploy/linux/` units (`After=ollama.service`), backup timer, and controlled Telegram digest dry-run after `P43-01` promotion. |
