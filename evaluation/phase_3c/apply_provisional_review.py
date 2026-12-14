"""
Incorporate the 25 AI-assisted headline-based provisional reviews into a separate
versioned review dataset without modifying or erasing original heuristic fields.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
P3R_DIR = ROOT / "evaluation" / "phase_3r" / "datasets"
OUT_DATASETS = ROOT / "evaluation" / "phase_3c" / "datasets"
OUT_RESULTS = ROOT / "evaluation" / "phase_3c" / "results"

PROVISIONAL_REVIEWS: dict[str, tuple[str, str, str]] = {
    "real_c530ccf18939": ("RELEVANT", "HIGH", "Foundation model announcement"),
    "real_e81222d19300": ("RELEVANT", "HIGH", "Applied AI security and software engineering"),
    "real_41662e5aecd5": ("UNCERTAIN", "LOW", "Corporate investment headline; inspect AI connection"),
    "real_cf030aa2cfc2": ("UNCERTAIN", "UNKNOWN", "Human rights topic; inspect AI-specific context"),
    "real_262bf506e3e1": ("RELEVANT", "LOW", "Regional AI privacy and governance information"),
    "real_d07834eb3d56": ("RELEVANT", "MEDIUM", "AI infrastructure resource consumption"),
    "real_ed1489c8631c": ("UNCERTAIN", "UNKNOWN", "Determine whether vulnerability response concerns AI"),
    "real_9d9823e93f22": ("RELEVANT", "LOW", "Enterprise adoption of AI models"),
    "real_4f74d0be6288": ("RELEVANT", "HIGH", "Potentially significant AI-related cryptography development"),
    "real_7dd96501f27b": ("RELEVANT", "LOW", "Public-sector AI adoption"),
    "real_d5586bff1aad": ("RELEVANT", "MEDIUM", "Coding agent productivity case study; verify evidence"),
    "real_4cb875fa8c03": ("RELEVANT", "MEDIUM", "AI-enabled workflow security"),
    "real_5bd1befd09e0": ("UNCERTAIN", "UNKNOWN", "Determine direct relationship to AI"),
    "real_29451cfad35c": ("RELEVANT", "MEDIUM", "Applied AI security tooling"),
    "real_b0b0d8a03e09": ("RELEVANT", "MEDIUM", "Adaptive software testing; verify AI implementation"),
    "real_0578a492dd71": ("RELEVANT", "HIGH", "Major AI infrastructure partnership"),
    "real_c342853d324f": ("RELEVANT", "MEDIUM", "Enterprise agentic systems"),
    "real_a435f3dde9cf": ("RELEVANT", "MEDIUM", "Applied AI agents for small businesses"),
    "real_7758c04a6293": ("RELEVANT", "MEDIUM", "Scientific application of AI"),
    "real_89a905d5eae9": ("RELEVANT", "HIGH", "Large-scale coding agent deployment"),
    "real_b0689cf87ab5": ("RELEVANT", "MEDIUM", "AI industry collaboration; inspect technical significance"),
    "real_a66c1182f978": ("RELEVANT", "HIGH", "AI audio and transcription capabilities"),
    "real_a65a484546ff": ("RELEVANT", "HIGH", "AI model for biomedical research"),
    "real_8a3a6b050a30": ("RELEVANT", "HIGH", "AI scientific data curation and citation verification"),
    "real_616293296550": ("RELEVANT", "MEDIUM", "Specialized scientific AI developer capabilities"),
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    OUT_DATASETS.mkdir(parents=True, exist_ok=True)
    OUT_RESULTS.mkdir(parents=True, exist_ok=True)

    batch = load_jsonl(P3R_DIR / "manual_review_batch.jsonl")
    all_real = {r["id"]: r for r in load_jsonl(P3R_DIR / "real_relevance_articles.jsonl")}

    enriched_rows: list[dict[str, Any]] = []
    heuristic_missed_relevant: list[str] = []

    for row in batch:
        aid = row["id"]
        full_meta = all_real.get(aid, {})
        prop_rel, prop_imp, reason = PROVISIONAL_REVIEWS[aid]
        out_row = {
            **row,
            "summary": full_meta.get("summary", ""),
            "proposed_relevance": prop_rel,
            "proposed_importance": prop_imp,
            "review_reason": reason,
            "review_provenance": "ai_assisted_headline_review_pending_human",
            "review_status": "pending_human_confirmation",
            "reviewed_content_scope": "headline_and_rss_summary",
            "human_confirmed_label": None,
        }
        enriched_rows.append(out_row)
        if row["heuristic_relevant"] == 0 and prop_rel == "RELEVANT":
            heuristic_missed_relevant.append(aid)

    out_path = OUT_DATASETS / "provisional_reviewed_batch.jsonl"
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in enriched_rows) + "\n",
        encoding="utf-8",
    )

    summary = {
        "total_reviewed": len(enriched_rows),
        "review_provenance": "ai_assisted_headline_review_pending_human",
        "proposed_relevance_counts": dict(Counter(r["proposed_relevance"] for r in enriched_rows)),
        "proposed_importance_counts": dict(Counter(r["proposed_importance"] for r in enriched_rows)),
        "heuristic_relevant_counts_in_batch": dict(Counter(r["heuristic_relevant"] for r in enriched_rows)),
        "synthetic_pred_counts_in_batch": dict(Counter(r["synthetic_pred"] for r in enriched_rows)),
        "heuristic_incorrectly_excluded_count": len(heuristic_missed_relevant),
        "heuristic_incorrectly_excluded_ids": heuristic_missed_relevant,
        "note": "Targeted disagreement batch (not a random population sample). Do not convert UNCERTAIN into IRRELEVANT.",
    }
    (OUT_RESULTS / "review_disagreement_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
