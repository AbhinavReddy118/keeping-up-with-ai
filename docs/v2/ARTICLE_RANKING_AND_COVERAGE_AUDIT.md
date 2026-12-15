# Article Ranking and Source Coverage Audit

Source data: [`evaluation/phase_4_2/results/audit_metrics.json`](../../evaluation/phase_4_2/results/audit_metrics.json).

---

## 1. 11-Source Coverage Matrix

| Source | Category | Enabled | Persisted | Accepted | Needs Enrich | Quarantined | Enriched | Enrich Failed | Analyzed | Newest `published_at` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| OpenAI News | `official_lab` | Yes | 1,374 | 640 | 8 | 726 | 1 | 0 | 2 | `2026-12-15T06:00:00Z` |
| Google DeepMind Blog | `official_lab` | Yes | 97 | 61 | 36 | 0 | 3 | 0 | 0 | `2026-12-11T14:59:34Z` |
| Google Research Blog | `official_lab` | Yes | 100 | 0 | 100 | 0 | 1 | 0 | 0 | `2026-12-11T17:00:02Z` |
| Microsoft Research | `official_lab` | Yes | 10 | 10 | 0 | 0 | 0 | 0 | 0 | `2026-12-14T17:01:03Z` |
| Hugging Face Blog | `open_source_engineering` | Yes | 897 | 0 | 224 | 673 | 12 | 0 | 3 | `2026-12-15T15:13:08Z` |
| Ollama Releases | `open_source_engineering` | Yes | 9 | 8 | 1 | 0 | 0 | 0 | 0 | `2026-12-14T20:48:44Z` |
| Hugging Face Transformers Releases | `open_source_engineering` | Yes | 2 | 2 | 0 | 0 | 0 | 0 | 0 | `2026-12-11T15:39:17Z` |
| MIT Tech Review AI | `industry_news` | Yes | 11 | 11 | 0 | 0 | 0 | 0 | 1 | `2026-12-15T08:24:23Z` |
| TechCrunch AI | `industry_news` | Yes | 25 | 25 | 0 | 0 | 11 | 0 | 6 | `2026-12-15T15:11:14Z` |
| arXiv CS.AI Papers | `research_paper` | Yes | 0 | 0 | 0 | 0 | 0 | 0 | 0 | `null` |
| Hacker News AI | `community_aggregator` | Yes | 39 | 39 | 0 | 0 | 33 | 6 | 37 | `2026-12-15T15:22:07Z` |
| Sample Disabled Feed | `other` | No | 0 | 0 | 0 | 0 | 0 | 0 | 0 | `null` |

### Key Coverage Observations
1. **All 10 enabled feeds polled cleanly** (`consecutive_failures = 0`, `last_error = null`).
2. **`arXiv CS.AI Papers` yielded `0` persisted rows** during the 2026-12-15 window (`last_success_at = 2026-12-15 05:45:26`), requiring verification of arXiv weekend/holiday feed emptiness vs. selector filtering.
3. **`Google Research Blog` (`100/100`) and `Hugging Face Blog` (`224/224` non-quarantined)** are flagged `needs_enrichment`, creating a backlog ahead of analysis.

---

## 2. Deterministic Ranking Audit (`ranked_total = 49`)

All `49` completed analyses were scored and ranked by `ranking/scorer.py`:

- **Rank #1:** `id=2539` (`score=0.9709`, `rel=0.95`, `nov=1.0`, `rec=0.99`, `Hugging Face Blog`) — *"Building Robust and Domain-Adapted Tabular Foundation Models"*
- **Rank #2:** `id=2548` (`score=0.8958`, `rel=0.95`, `nov=0.7`, `rec=0.99`, `Hacker News AI`) — *"Scientists use AI, according to new Google and MIT data"*
- **Rank #8:** `id=2545` (`score=0.8533`, `rel=0.85`, `nov=0.7`, `rec=0.98`, `TechCrunch AI`) — *"Neuralwatt says it can double inference capacity without new power plants — here’s how"*
- **Rank #40:** `id=1` (`score=0.4583`, `rel=0.1`, `nov=0.4`, `rec=0.92`, `OpenAI News`) — *"OpenAI and NORAD bring more holiday magic to “NORAD Tracks Santa”"*
- **Rank #49:** `id=2434` (`score=0.2574`, `rel=0.0`, `nov=0.1`, `rec=0.94`, `Hacker News AI`) — *"Haiku OS Bans AI, Prompting Board Member Resignation [video]"*

### Identified Ranking Defect (`AUDIT-05`)
Ranks `#45` (`id=2426`, *"Information mutation across AI-agent communication architectures"*, `score=0.3339`) and `#46` (`id=2435`, *"Brazil's Nubank will provide an MCP server for AI agents"*, `score=0.3324`) are genuinely AI-relevant `Hacker News AI` items that received `rel=0.00` because enrichment failed (`6` HN enrichment failures) and the LLM received only HN's metadata-only RSS boilerplate (`Article URL / Comments URL`).
