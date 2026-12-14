# Phase 2 Deduplication Design

## 1. Multi-Layer Persistent Deduplication Architecture

```mermaid
flowchart TD
    In["Normalized Article"] --> Canon["canonicalize_url()"]
    Canon --> FP["compute_content_fingerprint() + compute_title_fingerprint()"]
    FP --> Exact{"find_existing_exact_duplicate()<br/>1. canonical_url<br/>2. (source, source_entry_id)<br/>3. content_fingerprint (substantive only)"}
    Exact -->|Match + Same FP| Suppress["Log duplicate_relations (suppressed=1)<br/>Skip insert & job"]
    Exact -->|Match + Changed FP| Update["Update existing article summary/FP<br/>Preserve ID & provenance"]
    Exact -->|No Match| Cand["find_near_duplicate()<br/>7-day window, max 250 rows, shared token block"]
    Cand -->|Shadow Match| SaveShadow["Save article + log duplicate_relations (suppressed=0)"]
    Cand -->|No Match| SaveNew["Save article + enqueue job"]
```

## 2. Canonicalization Rules (`canonicalization.py`)
- Lowercases scheme and host; strips default ports (`:80`, `:443`).
- Preserves HTTP vs. HTTPS and preserves subdomains.
- Normalizes path percent-encoding and strips trailing `/` on non-root paths.
- Removes recognized tracking parameters (`utm_*`, `fbclid`, `gclid`, `mc_cid`, `mc_eid`, `ref`, `source`, `si`, etc.) while sorting and preserving meaningful query parameters (`?id=`, `?v=`, etc.).
- Strips anchor fragments (`#comments`), preserving SPA hash routes (`#!/...`, `#/...`).
- Strictly idempotent: `canonicalize_url(canonicalize_url(u)) == canonicalize_url(u)`.

## 3. Fingerprinting & Empty-Content Protection (`fingerprinting.py`)
- Uses Unicode NFKC normalization + lowercase + punctuation stripping + SHA-256.
- `is_substantive_text()` requires `>= 40` normalized chars and `>= 6` words before generating a `content_fingerprint`. Articles with missing/trivial summaries return `""` so they never collide falsely.
- Identical titles alone are **never** treated as definitive exact duplicates.

## 4. Near-Duplicate Algorithm & Policy (`deduplication.py`)
- **Candidate Retrieval:** Queries only recent rows (`created_at >= datetime('now', '-7 days')`, `LIMIT 250`) and requires `>= 2` shared significant tokens (`>= 1` for short titles `< 4` tokens), eliminating $O(N^2)$ scans.
- **Similarity:** Weighted `0.6 * SequenceMatcher + 0.4 * token_jaccard` (`threshold=0.86`, `short_title_threshold=0.92`).
- **Shadow Mode Default (`near_dup_auto_suppress=False`):** Logs potential near-duplicates in `duplicate_relations` with `suppressed=0`, preserving independent reporting (e.g., official blog + benchmark/news coverage).

## 5. Retention & Backfill Compatibility
- `backfill_article_fingerprints()` safely populates `canonical_url`, `title_fingerprint`, and `content_fingerprint` on historical rows without deleting records.
- When `retention.py` archives and deletes articles older than 30 days, `duplicate_relations` rows cascade-delete (`ON DELETE CASCADE`), preventing unbounded growth while keeping recent-window deduplication active.
