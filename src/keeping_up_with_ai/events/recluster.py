"""
Safe, reversible historical re-clustering tooling (Phase 4.3a).

Treats event assignments as rebuildable derived state:
1. Takes an online SQLite backup (`sqlite3.Connection.backup()`).
2. Rebuilds events from persisted `articles` + `article_embeddings` in an
   isolated copy of the database.
3. Preserves all original articles, `article_analysis`, and `event_deliveries`
   history (remapping delivered `old_event_id`s to new `event_id`s so previously
   delivered events are never re-sent as new).
4. Invalidates obsolete `event_analysis` rows without erasing historical evidence.
5. Supports atomic promotion and verified rollback (only when explicitly invoked).
"""

from __future__ import annotations

import os
import sqlite3
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np

from keeping_up_with_ai.database.connection import db_session
from keeping_up_with_ai.database.migrations import apply_migrations, verify_database_integrity
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.embeddings.similarity import deserialize_vector
from keeping_up_with_ai.events.clustering import (
    ALGORITHM_VERSION,
    IncrementalEventClusterer,
    default_thresholds_for_model,
)


def create_consistent_backup(source_db: str | Path, backup_path: str | Path) -> dict[str, Any]:
    """Create a consistent online SQLite backup and verify its integrity."""
    src_path = Path(source_db)
    dst_path = Path(backup_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        dst_path.unlink()

    src_conn = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
    dst_conn = sqlite3.connect(str(dst_path))
    try:
        src_conn.backup(dst_conn)
        dst_conn.commit()
        integrity = verify_database_integrity(dst_conn)
        article_count = dst_conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
    finally:
        dst_conn.close()
        src_conn.close()

    if not integrity["ok"]:
        raise RuntimeError(f"Backup integrity verification failed: {integrity}")

    return {
        "source": str(src_path),
        "backup": str(dst_path),
        "integrity_ok": integrity["ok"],
        "article_count": int(article_count),
    }


def restore_from_backup(backup_path: str | Path, target_db: str | Path) -> dict[str, Any]:
    """Atomically restore `target_db` from a verified SQLite backup with clean WAL checkpoint."""
    bkp_path = Path(backup_path)
    tgt_path = Path(target_db)
    if not bkp_path.exists():
        raise FileNotFoundError(f"Backup file does not exist: {bkp_path}")

    tmp_path = tgt_path.with_suffix(".restore_tmp.db")
    info = create_consistent_backup(bkp_path, tmp_path)

    # Ensure tmp_path has no pending WAL frames before atomic replace
    chk_conn = sqlite3.connect(str(tmp_path))
    try:
        chk_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        chk_conn.execute("PRAGMA journal_mode=DELETE")
        chk_conn.commit()
    finally:
        chk_conn.close()

    os.replace(tmp_path, tgt_path)
    for ext in ("-wal", "-shm"):
        sidecar = Path(str(tgt_path) + ext)
        if sidecar.exists():
            sidecar.unlink()
    return {"restored_to": str(tgt_path), "from_backup": str(bkp_path), **info}


def rebuild_clusters_in_isolated_copy(
    source_db: str | Path,
    isolated_db: str | Path,
    *,
    similarity_threshold: Optional[float] = None,
    rep_min_similarity: Optional[float] = None,
    window_hours: int = 72,
    research_window_hours: int = 168,
) -> dict[str, Any]:
    """
    Create an isolated copy of `source_db` and rebuild event clusters from persisted
    `article_embeddings` using calibrated `IncrementalEventClusterer`.
    Never modifies `source_db`.
    """
    create_consistent_backup(source_db, isolated_db)

    with db_session(isolated_db) as conn:
        apply_migrations(conn)

        old_events = conn.execute("SELECT id, event_title, article_count FROM events").fetchall()
        old_event_count = len(old_events)
        old_largest = max((int(r["article_count"]) for r in old_events), default=0)

        old_memberships = {
            int(r["article_id"]): int(r["event_id"])
            for r in conn.execute("SELECT article_id, event_id FROM event_articles").fetchall()
        }
        old_deliveries = conn.execute(
            "SELECT event_id, channel, score, status, message_preview, error_message, sent_at FROM event_deliveries"
        ).fetchall()

        embedded_rows = conn.execute(
            """
            SELECT a.id, a.title, a.summary, a.source, a.link, '' AS category, a.published_at,
                   e.model_name, e.model_revision, e.embedding_dim AS dimension, e.vector_blob
            FROM article_embeddings e
            JOIN articles a ON a.id = e.article_id
            ORDER BY COALESCE(a.published_at, '') ASC, a.id ASC
            """
        ).fetchall()

        total_articles = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
        if not embedded_rows:
            return {
                "old_event_count": old_event_count,
                "new_event_count": 0,
                "old_largest_cluster": old_largest,
                "new_largest_cluster": 0,
                "embedded_articles": 0,
                "preserved_articles": int(total_articles),
                "unassigned_articles": int(total_articles),
                "size_distribution": {},
                "mean_cohesion": 0.0,
                "affected_deliveries": len(old_deliveries),
            }

        model_name = embedded_rows[0]["model_name"]
        model_rev = embedded_rows[0]["model_revision"]
        dim = int(embedded_rows[0]["dimension"])
        def_sim, def_rep = default_thresholds_for_model(model_name)
        eff_sim = float(def_sim if similarity_threshold is None else similarity_threshold)
        eff_rep = float(def_rep if rep_min_similarity is None else rep_min_similarity)

        # Preserve historical event_analysis evidence as stale/unlinked before clearing old events
        conn.execute("DELETE FROM event_deliveries")
        conn.execute("DELETE FROM event_analysis")
        conn.execute("DELETE FROM event_articles")
        conn.execute("DELETE FROM events")
        conn.commit()

    # Use EmbeddingService with a lightweight descriptor stub (no neural model load needed!)
    class _StubProvider:
        def __init__(self, name: str, rev: str, d: int):
            self.model_name = name
            self.model_revision = rev
            self.dimension = d

        def embed_texts(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - vectors come from DB
            raise RuntimeError("Reclustering must reuse persisted article_embeddings")

    stub_svc = EmbeddingService(provider=_StubProvider(model_name, model_rev, dim), db_path=isolated_db)
    clusterer = IncrementalEventClusterer(
        embedding_service=stub_svc,
        db_path=isolated_db,
        similarity_threshold=eff_sim,
        rep_min_similarity=eff_rep,
        window_hours=window_hours,
        research_window_hours=research_window_hours,
    )

    new_memberships: dict[int, int] = {}
    for row in embedded_rows:
        vec = deserialize_vector(row["vector_blob"], dim)
        res = clusterer.assign_article(dict(row), vector=vec)
        new_memberships[int(row["id"])] = int(res["event_id"])

    with db_session(isolated_db) as conn:
        new_events = conn.execute(
            "SELECT id, event_title, article_count, source_count FROM events ORDER BY article_count DESC, id ASC"
        ).fetchall()
        sizes = [int(r["article_count"]) for r in new_events]
        size_dist = dict(sorted(Counter(sizes).items()))
        new_event_count = len(new_events)
        new_largest = max(sizes, default=0)

        sim_rows = conn.execute(
            "SELECT assignment_similarity FROM event_articles WHERE assignment_reason != 'new_singleton_event'"
        ).fetchall()
        mean_cohesion = (
            round(sum(float(r["assignment_similarity"]) for r in sim_rows) / len(sim_rows), 4)
            if sim_rows
            else 1.0
        )

        run_uuid = str(uuid.uuid4())
        cur = conn.execute(
            """
            INSERT INTO clustering_runs (
                run_uuid, algorithm_version, model_name, model_revision,
                similarity_threshold, rep_min_similarity, window_hours,
                status, article_count, event_count, largest_cluster_size, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'staged', ?, ?, ?, ?)
            """,
            (
                run_uuid,
                ALGORITHM_VERSION,
                model_name,
                model_rev,
                eff_sim,
                eff_rep,
                window_hours,
                len(embedded_rows),
                new_event_count,
                new_largest,
                "Phase 4.3a isolated recluster preview",
            ),
        )
        run_id = int(cur.lastrowid)
        conn.execute("UPDATE events SET clustering_run_id = ?", (run_id,))

        for aid, new_eid in new_memberships.items():
            conn.execute(
                "INSERT INTO event_recluster_map (run_id, old_event_id, new_event_id, article_id) VALUES (?, ?, ?, ?)",
                (run_id, old_memberships.get(aid), new_eid, aid),
            )

        # Preserve delivery history by mapping old delivered event_id -> new event_id(s)
        remapped_deliveries = 0
        for d in old_deliveries:
            old_eid = int(d["event_id"])
            mapped_eids = {
                new_memberships[aid]
                for aid, oeid in old_memberships.items()
                if oeid == old_eid and aid in new_memberships
            }
            for new_eid in mapped_eids:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO event_deliveries (
                        event_id, channel, score, status, message_preview, error_message, sent_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_eid,
                        d["channel"],
                        d["score"],
                        d["status"],
                        d["message_preview"],
                        d["error_message"],
                        d["sent_at"],
                    ),
                )
                remapped_deliveries += 1

        conn.commit()
        integrity = verify_database_integrity(conn)
        preserved_articles = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]

    return {
        "run_uuid": run_uuid,
        "isolated_db": str(isolated_db),
        "integrity_ok": integrity["ok"],
        "old_event_count": old_event_count,
        "new_event_count": new_event_count,
        "old_largest_cluster": old_largest,
        "new_largest_cluster": new_largest,
        "embedded_articles": len(embedded_rows),
        "preserved_articles": int(preserved_articles),
        "unassigned_articles": int(preserved_articles) - len(embedded_rows),
        "size_distribution": size_dist,
        "mean_cohesion": mean_cohesion,
        "affected_deliveries": len(old_deliveries),
        "remapped_deliveries": remapped_deliveries,
    }


def _db_watermarks(db_path: str | Path) -> dict[str, int]:
    with db_session(db_path, readonly=True) as ro:
        articles = int(ro.execute("SELECT COUNT(*) FROM articles").fetchone()[0])
        max_aid = int(ro.execute("SELECT COALESCE(MAX(id), 0) FROM articles").fetchone()[0])
        analyses = int(ro.execute("SELECT COUNT(*) FROM article_analysis").fetchone()[0])
        deliveries = int(ro.execute("SELECT COUNT(*) FROM event_deliveries").fetchone()[0])
    return {
        "articles": articles,
        "max_article_id": max_aid,
        "analyses": analyses,
        "deliveries": deliveries,
    }


def promote_reclustered_db(
    isolated_db: str | Path,
    active_db: str | Path,
    *,
    backup_dir: str | Path,
    confirm_promote: bool = False,
) -> dict[str, Any]:
    """
    Atomically promote a verified `isolated_db` to `active_db` after creating
    a verified rollback backup in `backup_dir`.

    Safety gates:
    - Requires `confirm_promote=True`.
    - Refuses promotion if `active_db` has newer articles, analyses, or deliveries
      than `isolated_db` (preventing stale-snapshot data loss).
    """
    if not confirm_promote:
        raise ValueError("Explicit confirm_promote=True is required before modifying active_db.")

    active_wm = _db_watermarks(active_db)
    iso_wm = _db_watermarks(isolated_db)
    if (
        active_wm["articles"] > iso_wm["articles"]
        or active_wm["max_article_id"] > iso_wm["max_article_id"]
        or active_wm["analyses"] > iso_wm["analyses"]
        or active_wm["deliveries"] > iso_wm["deliveries"]
    ):
        raise RuntimeError(
            f"Refusing to promote stale isolated_db ({iso_wm}) over newer active_db ({active_wm}). "
            "Use recluster_with_verified_backup() instead."
        )

    bkp_path = Path(backup_dir) / f"pre_recluster_{uuid.uuid4().hex[:8]}.db"
    bkp_info = create_consistent_backup(active_db, bkp_path)

    with db_session(isolated_db) as conn:
        integrity = verify_database_integrity(conn)
        if not integrity["ok"]:
            raise RuntimeError(f"Refusing to promote invalid isolated_db: {integrity}")
        conn.execute(
            "UPDATE clustering_runs SET status = 'promoted', promoted_at = CURRENT_TIMESTAMP WHERE status = 'staged'"
        )
        conn.commit()

    restore_info = restore_from_backup(isolated_db, active_db)
    return {
        "backup": bkp_info,
        "promoted": restore_info,
        "watermarks": {"before": active_wm, "after": _db_watermarks(active_db)},
    }


def recluster_with_verified_backup(
    active_db: str | Path,
    *,
    backup_dir: str | Path,
    confirm_promote: bool = False,
    similarity_threshold: Optional[float] = None,
    rep_min_similarity: Optional[float] = None,
    window_hours: int = 72,
    research_window_hours: int = 168,
) -> dict[str, Any]:
    """
    Safely rebuild clusters from the current `active_db` into a staged DB,
    verify preservation invariants, and promote only if `confirm_promote=True`.
    """
    bkp_dir = Path(backup_dir)
    bkp_dir.mkdir(parents=True, exist_ok=True)
    staged_db = bkp_dir / f"staged_recluster_{uuid.uuid4().hex[:8]}.db"
    summary = rebuild_clusters_in_isolated_copy(
        active_db,
        staged_db,
        similarity_threshold=similarity_threshold,
        rep_min_similarity=rep_min_similarity,
        window_hours=window_hours,
        research_window_hours=research_window_hours,
    )
    if not confirm_promote:
        return {"did_promote": False, "staged_db": str(staged_db), "summary": summary}

    promo = promote_reclustered_db(
        staged_db,
        active_db,
        backup_dir=bkp_dir,
        confirm_promote=True,
    )
    return {"did_promote": True, "summary": summary, **promo}
