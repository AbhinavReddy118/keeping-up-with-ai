"""
Phase 4.3d system validation & fresh SQLite snapshot reconciliation.

Reads `data/news_digest.db` via an online `sqlite3.Connection.backup()` snapshot
and compares runtime observability metrics against `reclustered_preview.db`
without modifying `data/news_digest.db`.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from keeping_up_with_ai.events.recluster import create_consistent_backup
from keeping_up_with_ai.pipeline.observability import collect_runtime_metrics

ROOT = Path(__file__).resolve().parents[2]
ACTIVE_DB = ROOT / "data" / "news_digest.db"
PREVIEW_DB = ROOT / "evaluation" / "phase_4_3" / "results" / "reclustered_preview.db"
OUT_PATH = ROOT / "evaluation" / "phase_4_3" / "results" / "phase_4_3d_validation.json"


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        snap = Path(td) / "active_snap.db"
        bkp_info = create_consistent_backup(ACTIVE_DB, snap)
        active_metrics = collect_runtime_metrics(snap)

    preview_metrics = collect_runtime_metrics(PREVIEW_DB) if PREVIEW_DB.exists() else None
    payload = {
        "snapshot_integrity_ok": bkp_info["integrity_ok"],
        "active_db_metrics": active_metrics,
        "reclustered_preview_metrics": preview_metrics,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
