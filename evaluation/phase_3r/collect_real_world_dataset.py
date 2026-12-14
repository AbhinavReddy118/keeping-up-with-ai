"""
Collect permitted public RSS/Atom metadata (title, link, short summary <= 350 chars,
published_at, source) from configured public feeds to construct real-world Phase 3R
evaluation datasets without storing full copyrighted article bodies.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import feedparser
import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from keeping_up_with_ai.config.sources import get_sources
from keeping_up_with_ai.processing.canonicalization import canonicalize_url
from keeping_up_with_ai.relevance.classifier import predict_keyword_baseline
from keeping_up_with_ai.relevance.preprocessing import clean_text

OUT_DIR = ROOT / "evaluation" / "phase_3r" / "datasets"

_PROMO_OR_NON_AI_RE = re.compile(
    r"\b(?:webinar|sponsor|podcast|newsletter signup|jobs|hiring|discount|deal|stock price)\b",
    re.IGNORECASE,
)


def fetch_public_entries(max_per_source: int = 35) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    with httpx.Client(timeout=15.0, follow_redirects=True, headers={"User-Agent": "KeepingUpWithAI-Research/2.0"}) as client:
        for src in get_sources(enabled_only=True):
            src_name = src["name"]
            src_url = src["url"]
            src_cat = src.get("category", "unknown")
            try:
                resp = client.get(src_url)
                resp.raise_for_status()
                parsed = feedparser.parse(resp.text)
                count = 0
                for entry in parsed.entries:
                    if count >= max_per_source:
                        break
                    title = clean_text(entry.get("title", ""))
                    link = str(entry.get("link") or "").strip()
                    if not title or not link:
                        continue
                    c_url = canonicalize_url(link)
                    if c_url in seen_urls:
                        continue
                    seen_urls.add(c_url)

                    raw_sum = entry.get("summary") or entry.get("description") or ""
                    summary = clean_text(raw_sum)[:350]
                    pub = entry.get("published") or entry.get("updated") or ""

                    # Heuristic bootstrap label ONLY (never claimed as human ground truth!)
                    kw_hit = predict_keyword_baseline({"title": title, "summary": summary})
                    promo_hit = bool(_PROMO_OR_NON_AI_RE.search(f"{title} {summary}"))
                    heuristic_rel = 1 if (kw_hit and not promo_hit) else 0
                    uncertain = bool((kw_hit and promo_hit) or (not kw_hit and src_cat in {"official_ai_lab", "academic_research"}))

                    records.append(
                        {
                            "id": f"real_{hashlib.sha256(c_url.encode()).hexdigest()[:12]}",
                            "title": title,
                            "summary": summary,
                            "link": c_url,
                            "source": src_name,
                            "source_category": src_cat,
                            "published_at": str(pub),
                            "heuristic_relevant": heuristic_rel,
                            "label_provenance": "heuristic_bootstrap_needs_review",
                            "needs_manual_review": uncertain,
                        }
                    )
                    count += 1
            except Exception as exc:
                print(f"[WARN] Skipping source {src_name}: {exc}", file=sys.stderr)
    return records


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = fetch_public_entries(max_per_source=35)

    # Chronological split: 60% train_bootstrap, 20% val_bootstrap, 20% test_bootstrap
    n = len(records)
    for idx, rec in enumerate(records):
        if idx < int(n * 0.6):
            rec["split"] = "train"
        elif idx < int(n * 0.8):
            rec["split"] = "validation"
        else:
            rec["split"] = "test"

    out_file = OUT_DIR / "real_relevance_articles.jsonl"
    with out_file.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    review_samples = [r for r in records if r["needs_manual_review"]][:25]
    (OUT_DIR / "manual_review_batch.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in review_samples) + "\n",
        encoding="utf-8",
    )

    summary = {
        "total_real_articles": len(records),
        "sources": dict(Counter(r["source"] for r in records)),
        "heuristic_relevant_counts": dict(Counter(r["heuristic_relevant"] for r in records)),
        "manual_review_batch_count": len(review_samples),
        "label_provenance": "heuristic_bootstrap_needs_review",
    }
    (OUT_DIR / "real_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
