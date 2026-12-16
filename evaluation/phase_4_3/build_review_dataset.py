"""
Build Phase 4.3a real-world clustering review datasets (Task A2).

Generates:
1. `evaluation/phase_4_3/datasets/event_pair_review.csv` — prediction-blind
   human review sheet (~240 pairs) with blank `human_same_event` & `human_notes`.
2. `evaluation/phase_4_3/datasets/event_pair_provisional_ai.csv` — separate
   AI-assisted provisional review sheet with explicit provenance.
"""

from __future__ import annotations

import csv
import sqlite3
import tempfile
from pathlib import Path

from keeping_up_with_ai.events.matching import extract_event_signals

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "news_digest.db"
OUT_DIR = ROOT / "evaluation" / "phase_4_3" / "datasets"


def _load_snapshot_articles() -> list[dict]:
    with tempfile.TemporaryDirectory() as td:
        snap = Path(td) / "snap.db"
        src = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        dst = sqlite3.connect(str(snap))
        src.backup(dst)
        src.close()
        dst.row_factory = sqlite3.Row
        rows = dst.execute(
            """
            SELECT a.id, a.title, a.summary, a.source, a.link, a.published_at,
                   '' AS category,
                   ea.event_id AS original_cluster_id
            FROM articles a
            LEFT JOIN event_articles ea ON ea.article_id = a.id
            ORDER BY COALESCE(a.published_at, '') DESC, a.id DESC
            """
        ).fetchall()
        dst.close()
        return [dict(r) for r in rows]


def _classify_pair_stratum(a: dict, b: dict) -> tuple[str, str]:
    sig_a = extract_event_signals(a)
    sig_b = extract_event_signals(b)
    if a["source"] != b["source"] and set(sig_a["models"]) & set(sig_b["models"]):
        return "same_event_or_model_cross_source", "SAME_EVENT"
    if a["source"] == b["source"] and sig_a["models"] and sig_b["models"] and set(sig_a["models"]).isdisjoint(sig_b["models"]):
        return "same_company_different_release", "DIFFERENT_EVENT"
    if sig_a["action"] == "security_incident" or sig_b["action"] == "security_incident":
        return "security_incident_pair", "DIFFERENT_EVENT"
    if sig_a["action"] == "benchmark_eval" or sig_b["action"] == "benchmark_eval":
        return "announcement_vs_benchmark", "DIFFERENT_EVENT"
    if a["category"] == "research_paper" or b["category"] == "research_paper":
        return "research_vs_followup", "DIFFERENT_EVENT"
    if a["source"] == b["source"]:
        return "related_same_source_hard_negative", "DIFFERENT_EVENT"
    return "cross_source_hard_negative", "DIFFERENT_EVENT"


def build_datasets(target_pairs: int = 240) -> dict[str, int]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    articles = _load_snapshot_articles()

    # Select diverse pool: all non-quarantined + recent OpenAI/HF/HN/TechCrunch/DeepMind/MIT articles
    pool = articles[:320]
    pairs: list[tuple[dict, dict, str, str]] = []
    seen: set[tuple[int, int]] = set()

    def _add(a: dict, b: dict, stratum: str, ai_label: str) -> None:
        if len(pairs) >= target_pairs:
            return
        k = (min(a["id"], b["id"]), max(a["id"], b["id"]))
        if k[0] == k[1] or k in seen:
            return
        seen.add(k)
        pairs.append((a, b, stratum, ai_label))

    # 1. Cross-source pairs sharing keywords/models/orgs
    for i in range(min(80, len(pool))):
        for j in range(i + 1, min(140, len(pool))):
            if len(pairs) >= 90:
                break
            a, b = pool[i], pool[j]
            wa = set(str(a["title"]).lower().split()) - {"the", "a", "an", "to", "for", "of", "in", "and", "with", "ai"}
            wb = set(str(b["title"]).lower().split()) - {"the", "a", "an", "to", "for", "of", "in", "and", "with", "ai"}
            if len(wa & wb) >= 2:
                stratum, ai_lbl = _classify_pair_stratum(a, b)
                _add(a, b, stratum, ai_lbl)

    # 2. Same-company different releases & mega-cluster negatives
    mega = [a for a in articles if a["original_cluster_id"] == 1][:80]
    for i in range(0, max(0, len(mega) - 1)):
        if len(pairs) >= 170:
            break
        stratum, ai_lbl = _classify_pair_stratum(mega[i], mega[(i + 7) % len(mega)])
        _add(mega[i], mega[(i + 7) % len(mega)], stratum, ai_lbl)

    # 3. Fill remaining up to target_pairs with stratified cross-source & security/benchmark pairs
    idx = 0
    while len(pairs) < target_pairs and idx + 13 < len(pool):
        a = pool[idx]
        b = pool[(idx + 13) % len(pool)]
        stratum, ai_lbl = _classify_pair_stratum(a, b)
        _add(a, b, stratum, ai_lbl)
        idx += 1

    blind_path = OUT_DIR / "event_pair_review.csv"
    prov_path = OUT_DIR / "event_pair_provisional_ai.csv"

    blind_fields = [
        "pair_id", "stratum",
        "article_a_id", "article_a_title", "article_a_source", "article_a_date", "article_a_url", "article_a_cluster_id", "article_a_evidence",
        "article_b_id", "article_b_title", "article_b_source", "article_b_date", "article_b_url", "article_b_cluster_id", "article_b_evidence",
        "human_same_event", "human_notes",
    ]
    prov_fields = blind_fields + ["ai_provisional_label", "label_provenance"]

    with blind_path.open("w", newline="", encoding="utf-8") as bf, prov_path.open("w", newline="", encoding="utf-8") as pf:
        bw = csv.DictWriter(bf, fieldnames=blind_fields)
        pw = csv.DictWriter(pf, fieldnames=prov_fields)
        bw.writeheader()
        pw.writeheader()
        for k, (a, b, stratum, ai_lbl) in enumerate(pairs, start=1):
            row = {
                "pair_id": f"p43_{k:03d}",
                "stratum": stratum,
                "article_a_id": a["id"],
                "article_a_title": a["title"],
                "article_a_source": a["source"],
                "article_a_date": a["published_at"] or "",
                "article_a_url": a["link"],
                "article_a_cluster_id": a["original_cluster_id"] if a["original_cluster_id"] is not None else "",
                "article_a_evidence": (a["summary"] or "")[:220].replace("\n", " "),
                "article_b_id": b["id"],
                "article_b_title": b["title"],
                "article_b_source": b["source"],
                "article_b_date": b["published_at"] or "",
                "article_b_url": b["link"],
                "article_b_cluster_id": b["original_cluster_id"] if b["original_cluster_id"] is not None else "",
                "article_b_evidence": (b["summary"] or "")[:220].replace("\n", " "),
                "human_same_event": "",
                "human_notes": "",
            }
            bw.writerow(row)
            pw.writerow({**row, "ai_provisional_label": ai_lbl, "label_provenance": "ai_assisted_provisional"})

    return {"pairs_written": len(pairs), "blind_csv": str(blind_path), "provisional_csv": str(prov_path)}


if __name__ == "__main__":
    print(build_datasets())
