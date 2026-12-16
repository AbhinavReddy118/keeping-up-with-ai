# Phase 4.3a — Historical Re-Clustering, Migration 009 & Rollback

---

## 1. Migration `009_recluster_versioning`

Added in `src/keeping_up_with_ai/database/migrations.py`:
- `clustering_runs`: records `run_uuid`, `algorithm_version`, `model_name`, `model_revision`, `similarity_threshold`, `rep_min_similarity`, `window_hours`, `status` (`staged` / `promoted`), counts, and timestamps.
- `event_recluster_map`: stores `(run_id, old_event_id, new_event_id, article_id)` so delivery history and audit provenance remain traceable.
- `events.clustering_run_id`: links rebuilt events to their `clustering_runs` record.

---

## 2. Isolated Preview Results (`data/news_digest.db` Untouched)

Executed `rebuild_clusters_in_isolated_copy()` into `evaluation/phase_4_3/results/reclustered_preview.db`:

| Metric | Active DB (Before) | Isolated Preview (After) |
| --- | ---: | ---: |
| **SQLite integrity (`PRAGMA integrity_check` & FK)** | `ok` (`0` violations) | `ok` (`0` violations) |
| **Total persisted `articles`** | `2,564` | `2,564` (`0` lost) |
| **Embedded articles clustered** | `230` | `230` (`0` unassigned among embedded) |
| **Event count** | `1` | `218` |
| **Largest cluster size** | `230` | `7` (`GPT-6 Astra` case studies) |
| **Cluster size distribution** | `{230: 1}` | `{1: 211, 2: 6, 7: 1}` |
| **Mean non-singleton cohesion** | `0.7678` | `0.7954` |
| **Affected `event_deliveries`** | `0` | `0` (`remapped_deliveries = 0`) |

### Observed Edge Case
One `2`-article cluster (`event id=89`) merged OpenAI's Oracle partnership (`id=133`) with ServiceNow (`id=129`) at `0.8272` similarity — an expected borderline semantic merge to monitor during human review.

---

## 3. Rollback Verification & Safety Gate

- **Verified round-trip:** `create_consistent_backup()` → `restore_from_backup(preview_db, sim_active)` → `restore_from_backup(backup, sim_active)` passed with `integrity_ok = True` and `article_count = 2,564`.
- **Mandatory Safety Gate:** `data/news_digest.db` was **NOT** modified. Promotion via `promote_reclustered_db()` awaits explicit owner approval.
