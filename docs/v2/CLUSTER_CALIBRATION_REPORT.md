# Phase 4.3a — Cluster Calibration & Evaluation Report

---

## 1. Forensics of the Historical `230`-Article Mega-Event

Read-only inspection of `data/news_digest.db` confirmed:
- `event id=1`: `"OpenAI and NORAD bring more holiday magic to “NORAD Tracks Santa”"`, `article_count = 230`, `source_count = 1` (all `OpenAI News`), spanning `2026-09-16T12:00:00Z` to `2026-12-14T20:00:00Z` (**89 days**).
- Lowest-similarity members included `Meet Skydive` (`0.5823`, `matching_organization`), `Get started with Daybreak Blue` (`0.637`), `GPT-6 Cyber` (`0.6418`), and `GPT-6.3 Astra` (`0.6462`).
- **Root causes:** (1) uncalibrated `(0.62, 0.50)` threshold for `BAAI/bge-small-en-v1.5`, (2) unused `window_hours` in `assign_article()`, (3) `+0.04` bonus for `matching_organization`, and (4) missing representative model IDs on the seed NORAD article.

---

## 2. Clustering Algorithm Before vs. After (`ALGORITHM_VERSION = "2.0"`)

| Dimension | Before (`1.0`) | After (`2.0`) |
| --- | --- | --- |
| **Model thresholds** | Calibrated in `d3f87b4` (`BGE: 0.80 / 0.68`) | Preserved `default_thresholds_for_model()` |
| **Temporal window** | `window_hours` unused in `assign_article()` | Enforced `72h` default (`168h` for research / explicit model or arXiv match) |
| **Org-only bonus** | `+0.04` for same org | `0.0` (org overlap alone never lowers threshold) |
| **Event-action guard** | None | Rejects incompatible pairs (e.g., `security_incident` vs `release_launch`, `funding_deal` vs `release_launch`) |
| **Cluster growth guard** | None | Tightens `rep_min_similarity` (`+0.04`) & `similarity_threshold` (`+0.01/article` up to `+0.05`) for `article_count >= 5` without explicit match |

---

## 3. Evaluation Results (`evaluation/phase_4_3/results/phase_4_3a_metrics.json`)

### A. Phase 3A Labeled Fixture (`78` articles, `MockEmbeddingProvider`)
- **Forward order:** Precision `1.0000`, Recall `0.2750`, F1 `0.4314`, B-cubed F1 `0.7365`, False Merges `0`
- **Reverse order:** Precision `1.0000`, Recall `0.2125`, F1 `0.3505`, B-cubed F1 `0.7104`, False Merges `0`
- **Arrival-order agreement:** `0.9983`

### B. Human Review Dataset (`Task A2`)
- Created `evaluation/phase_4_3/datasets/event_pair_review.csv` (`240` prediction-blind pairs with blank `human_same_event` / `human_notes`) and `event_pair_provisional_ai.csv` (`label_provenance = ai_assisted_provisional`).
- **Limitation:** Independent human labels are still pending, so real-world BGE precision/recall cannot yet be claimed as independently ground-truthed.

### C. Phase 4.3e Balanced Evaluation (`120` pairs: `60` positive / `60` hard-negative, `BAAI/bge-small-en-v1.5`)
Evaluated by `evaluation/phase_4_3/evaluate_balanced_clustering.py` (`evaluation/phase_4_3/results/phase_4_3e_balanced_eval.json`):
- **Uncalibrated `(0.62, 0.50)`:** Overall Precision `0.7532`, Recall `0.9667`, F1 `0.8467`, False Merges `19`, Largest Cluster `39` (`held_out` Precision `0.1818`).
- **Calibrated `(0.80, 0.68, 72h + guards)`:** Overall Precision `0.9649`, Recall `0.9167`, F1 `0.9402`, False Merges `2`, Largest Cluster `6` (`held_out` Precision `1.0000`, `0` false merges).
