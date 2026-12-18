"""
Build a balanced (~50% positive / ~50% negative) clustering evaluation dataset
at `evaluation/phase_4_3/datasets/balanced_event_pairs.csv`.

Combines:
- Labeled `same_event` and `hard_negative` pairs from `evaluation/phase_3a/datasets/`
- Verified real-world cross-source positives (`Skydive`, `WhatsApp CMA`) and
  real-world hard negatives from `data/news_digest.db` (read-only snapshot).
"""

from __future__ import annotations

import csv
import json
import sqlite3
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "news_digest.db"
P3A_ARTICLES = ROOT / "evaluation" / "phase_3a" / "datasets" / "articles.jsonl"
P3A_PAIRS = ROOT / "evaluation" / "phase_3a" / "datasets" / "pairs.jsonl"
OUT_CSV = ROOT / "evaluation" / "phase_4_3" / "datasets" / "balanced_event_pairs.csv"


def _load_db_articles(ids: list[int]) -> dict[int, dict]:
    with tempfile.TemporaryDirectory() as td:
        snap = Path(td) / "snap.db"
        src = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        dst = sqlite3.connect(str(snap))
        src.backup(dst)
        src.close()
        dst.row_factory = sqlite3.Row
        q_marks = ",".join("?" for _ in ids)
        rows = dst.execute(
            f"SELECT id, title, summary, source, link, published_at FROM articles WHERE id IN ({q_marks})",
            ids,
        ).fetchall()
        dst.close()
        return {int(r["id"]): dict(r) for r in rows}


def build_balanced_dataset() -> dict[str, int]:
    p3a_arts = {
        a["eval_id"]: a
        for a in (json.loads(l) for l in P3A_ARTICLES.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    p3a_pairs = [
        json.loads(l) for l in P3A_PAIRS.read_text(encoding="utf-8").splitlines() if l.strip()
    ]

    pos_p3a = [p for p in p3a_pairs if p.get("is_same_event") is True][:56]
    neg_p3a = [p for p in p3a_pairs if p.get("is_same_event") is False][:30]

    # Real-world DB positives (4) & real-world hard negatives (30)
    db_pos_ids = [(2543, 2425), (2, 2402), (2, 2423), (2402, 2423)]
    db_neg_ids = [
        (2541, 2429), (2543, 2418), (73, 79), (8, 15), (2561, 2562),
        (1, 8), (1, 2), (2, 9), (4, 9), (5, 6), (6, 7), (10, 17), (11, 18),
        (12, 19), (13, 20), (14, 21), (15, 22), (16, 24), (17, 23), (18, 25),
        (20, 29), (21, 25), (22, 28), (23, 31), (24, 32), (25, 30), (26, 34),
        (27, 33), (28, 35), (29, 36),
    ]
    needed_ids = sorted({i for pair in (db_pos_ids + db_neg_ids) for i in pair})
    db_arts = _load_db_articles(needed_ids)

    rows_out: list[dict] = []

    def _row(pid: str, split: str, same: int, prov: str, a: dict, b: dict, aid_a: str, aid_b: str) -> dict:
        return {
            "pair_id": pid,
            "split": split,
            "same_event": same,
            "label_provenance": prov,
            "article_a_id": aid_a,
            "article_a_title": a["title"],
            "article_a_source": a["source"],
            "article_a_date": a.get("published_at") or "",
            "article_a_summary": (a.get("summary") or "")[:300].replace("\n", " "),
            "article_a_link": a.get("link") or "",
            "article_b_id": aid_b,
            "article_b_title": b["title"],
            "article_b_source": b["source"],
            "article_b_date": b.get("published_at") or "",
            "article_b_summary": (b.get("summary") or "")[:300].replace("\n", " "),
            "article_b_link": b.get("link") or "",
        }

    idx = 1
    for p in pos_p3a:
        a = p3a_arts[p["article_a"]]
        b = p3a_arts[p["article_b"]]
        rows_out.append(_row(f"bal_{idx:03d}", p.get("split", "dev"), 1, "phase_3a_fixture", a, b, p["article_a"], p["article_b"]))
        idx += 1

    for i, (aid_a, aid_b) in enumerate(db_pos_ids):
        if aid_a in db_arts and aid_b in db_arts:
            split = "held_out" if i >= 2 else "dev"
            rows_out.append(_row(f"bal_{idx:03d}", split, 1, "db_cross_source_ai_assisted", db_arts[aid_a], db_arts[aid_b], f"db_{aid_a}", f"db_{aid_b}"))
            idx += 1

    for p in neg_p3a:
        a = p3a_arts[p["article_a"]]
        b = p3a_arts[p["article_b"]]
        rows_out.append(_row(f"bal_{idx:03d}", p.get("split", "dev"), 0, "phase_3a_fixture", a, b, p["article_a"], p["article_b"]))
        idx += 1

    for i, (aid_a, aid_b) in enumerate(db_neg_ids):
        if aid_a in db_arts and aid_b in db_arts:
            split = "held_out" if i >= 15 else "dev"
            rows_out.append(_row(f"bal_{idx:03d}", split, 0, "db_hard_negative_ai_assisted", db_arts[aid_a], db_arts[aid_b], f"db_{aid_a}", f"db_{aid_b}"))
            idx += 1

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows_out[0].keys())
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)

    pos_total = sum(r["same_event"] for r in rows_out)
    neg_total = len(rows_out) - pos_total
    return {"total_pairs": len(rows_out), "positives": pos_total, "negatives": neg_total, "out_csv": str(OUT_CSV)}


if __name__ == "__main__":
    print(build_balanced_dataset())
