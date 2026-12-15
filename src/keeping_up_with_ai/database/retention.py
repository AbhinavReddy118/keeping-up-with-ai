"""
Rolling retention window. Old articles (plus their analysis and delivery metadata)
move to an archive DB and are safely removed from the live database in FK-safe order.

Default: 30 days, configurable via RETENTION_DAYS env. Set to 0 to disable.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from keeping_up_with_ai.config import settings
from keeping_up_with_ai.database.connection import db_session

logger = logging.getLogger(__name__)

ARCHIVE_PATH = Path(settings.DATABASE_PATH).with_name("news_digest_archive.db")

ACTIVE_QUEUE_STAGES = ("NEW", "ENRICHED", "ANALYSIS_PENDING", "ANALYZING", "RETRY_WAIT")


def _retention_days() -> int:
    try:
        return max(0, int(os.environ.get("RETENTION_DAYS", "30")))
    except (TypeError, ValueError):
        return 30


def _ensure_archive_schema(arch: sqlite3.Connection) -> None:
    arch.execute(
        """
        CREATE TABLE IF NOT EXISTS articles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_id INTEGER,
            title TEXT NOT NULL,
            link TEXT UNIQUE NOT NULL,
            summary TEXT,
            source TEXT NOT NULL,
            published_at TEXT,
            raw_content TEXT,
            content TEXT,
            enrichment_status TEXT,
            enrichment_error TEXT,
            enriched_at TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            archived_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    # Upgrade legacy archive DBs lacking newer columns
    existing = {r[1] for r in arch.execute("PRAGMA table_info(articles)").fetchall()}
    for col, col_def in [
        ("original_id", "INTEGER"),
        ("content", "TEXT"),
        ("enrichment_status", "TEXT"),
        ("enrichment_error", "TEXT"),
        ("enriched_at", "TIMESTAMP"),
        ("archived_at", "TIMESTAMP"),
    ]:
        if col not in existing:
            arch.execute(f"ALTER TABLE articles ADD COLUMN {col} {col_def}")

    arch.execute("CREATE INDEX IF NOT EXISTS idx_archive_pub ON articles(published_at)")

    arch.execute(
        """
        CREATE TABLE IF NOT EXISTS archived_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            article_link TEXT NOT NULL,
            relevance_score REAL,
            summary TEXT,
            event_type TEXT,
            novelty TEXT,
            confidence REAL,
            provider TEXT,
            model TEXT,
            status TEXT,
            archived_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    arch.execute(
        """
        CREATE TABLE IF NOT EXISTS archived_deliveries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            article_link TEXT NOT NULL,
            channel TEXT,
            score REAL,
            status TEXT,
            sent_at TIMESTAMP,
            archived_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def prune_articles(db_path=None, archive_path=None, days: int | None = None) -> dict:
    """
    Move articles older than `days` to an archive DB and delete from main in FK-safe order.

    Safety guarantees:
    - Never deletes articles with active analysis jobs (`ACTIVE_QUEUE_STAGES`).
    - Commits the archive DB *before* deleting from the main DB so failed archival
      never loses source records.
    - Cleans all child tables (`arxiv_selection_log`, `article_deliveries`,
      `article_analysis`, `article_pipeline_state`) before deleting from `articles`.
    """
    if days is None:
        days = _retention_days()
    if days <= 0:
        return {"enabled": False, "archived": 0, "deleted": 0, "skipped_active": 0, "cutoff": None}

    resolved_db = Path(db_path) if db_path else Path(settings.DATABASE_PATH)
    resolved_arch = (
        Path(archive_path)
        if archive_path
        else resolved_db.with_name("news_digest_archive.db")
    )

    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    archived = 0
    deleted = 0
    skipped_active = 0

    with db_session(resolved_db) as main, db_session(resolved_arch) as arch:
        _ensure_archive_schema(arch)

        placeholders = ",".join("?" for _ in ACTIVE_QUEUE_STAGES)
        # Count active articles older than cutoff that are protected
        skipped_active = main.execute(
            f"""
            SELECT COUNT(*) FROM articles a
            JOIN article_pipeline_state p ON a.id = p.article_id
            WHERE a.published_at IS NOT NULL AND a.published_at < ?
              AND p.stage IN ({placeholders})
            """,
            (cutoff, *ACTIVE_QUEUE_STAGES),
        ).fetchone()[0]

        old_rows = main.execute(
            f"""
            SELECT a.* FROM articles a
            LEFT JOIN article_pipeline_state p ON a.id = p.article_id
            WHERE a.published_at IS NOT NULL
              AND a.published_at < ?
              AND (p.stage IS NULL OR p.stage NOT IN ({placeholders}))
            """,
            (cutoff, *ACTIVE_QUEUE_STAGES),
        ).fetchall()

        if not old_rows:
            return {
                "enabled": True,
                "archived": 0,
                "deleted": 0,
                "skipped_active": skipped_active,
                "cutoff": cutoff,
                "archive_path": str(resolved_arch),
            }

        archivable_ids: list[int] = []
        for row in old_rows:
            aid = row["id"]
            link = row["link"]
            arch.execute(
                """
                INSERT OR IGNORE INTO articles (
                    original_id, title, link, summary, source, published_at,
                    raw_content, content, enrichment_status, enrichment_error,
                    enriched_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    row["title"],
                    link,
                    row["summary"],
                    row["source"],
                    row["published_at"],
                    row["raw_content"],
                    row["content"] if "content" in row.keys() else None,
                    row["enrichment_status"] if "enrichment_status" in row.keys() else None,
                    row["enrichment_error"] if "enrichment_error" in row.keys() else None,
                    row["enriched_at"] if "enriched_at" in row.keys() else None,
                    row["created_at"],
                ),
            )
            if arch.execute("SELECT changes()").fetchone()[0] > 0:
                archived += 1

            # Archive related analysis & delivery records if present
            ana = main.execute(
                "SELECT relevance_score, summary, event_type, novelty, confidence, provider, model, status FROM article_analysis WHERE article_id = ?",
                (aid,),
            ).fetchone()
            if ana is not None:
                arch.execute(
                    """
                    INSERT INTO archived_analysis (
                        article_link, relevance_score, summary, event_type,
                        novelty, confidence, provider, model, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        link,
                        ana["relevance_score"],
                        ana["summary"],
                        ana["event_type"],
                        ana["novelty"],
                        ana["confidence"],
                        ana["provider"],
                        ana["model"],
                        ana["status"],
                    ),
                )

            dlv = main.execute(
                "SELECT channel, score, status, sent_at FROM article_deliveries WHERE article_id = ?",
                (aid,),
            ).fetchone()
            if dlv is not None:
                arch.execute(
                    """
                    INSERT INTO archived_deliveries (article_link, channel, score, status, sent_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (link, dlv["channel"], dlv["score"], dlv["status"], dlv["sent_at"]),
                )

            archivable_ids.append(aid)

        # Commit archive BEFORE deleting from main DB so a failed archival never loses data
        arch.commit()

        for aid in archivable_ids:
            # Reassign or archive any event whose representative_article_id is being pruned
            rep_events = main.execute(
                "SELECT id FROM events WHERE representative_article_id = ?",
                (aid,),
            ).fetchall()
            for ev in rep_events:
                eid = ev["id"]
                alt = main.execute(
                    "SELECT article_id FROM event_articles WHERE event_id = ? AND article_id != ? LIMIT 1",
                    (eid, aid),
                ).fetchone()
                if alt:
                    main.execute(
                        "UPDATE events SET representative_article_id = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                        (alt["article_id"], eid),
                    )
                else:
                    main.execute(
                        "UPDATE events SET representative_article_id = NULL, status = 'archived', updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                        (eid,),
                    )

            # Track affected events before removing event_articles membership
            member_events = [
                r["event_id"]
                for r in main.execute(
                    "SELECT event_id FROM event_articles WHERE article_id = ?",
                    (aid,),
                ).fetchall()
            ]
            main.execute("DELETE FROM event_articles WHERE article_id = ?", (aid,))
            for eid in member_events:
                main.execute(
                    """
                    UPDATE events
                    SET article_count = MAX(0, (SELECT COUNT(*) FROM event_articles WHERE event_id = ?)),
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (eid, eid),
                )
                try:
                    from keeping_up_with_ai.events.jobs import enqueue_or_refresh_event_job

                    enqueue_or_refresh_event_job(eid, conn=main)
                except Exception:
                    pass
            main.execute("DELETE FROM inference_cache WHERE article_id = ?", (aid,))
            main.execute("DELETE FROM inference_attempts WHERE article_id = ?", (aid,))
            main.execute("DELETE FROM user_feedback WHERE article_id = ?", (aid,))
            main.execute("DELETE FROM inference_decisions WHERE article_id = ?", (aid,))
            main.execute("DELETE FROM article_relevance WHERE article_id = ?", (aid,))
            main.execute("DELETE FROM article_embeddings WHERE article_id = ?", (aid,))
            main.execute("DELETE FROM arxiv_selection_log WHERE article_id = ?", (aid,))
            main.execute("DELETE FROM article_deliveries WHERE article_id = ?", (aid,))
            main.execute("DELETE FROM article_analysis WHERE article_id = ?", (aid,))
            main.execute("DELETE FROM article_pipeline_state WHERE article_id = ?", (aid,))
            main.execute("DELETE FROM articles WHERE id = ?", (aid,))
            deleted += 1

        main.commit()

    return {
        "enabled": True,
        "archived": archived,
        "deleted": deleted,
        "skipped_active": skipped_active,
        "cutoff": cutoff,
        "archive_path": str(resolved_arch),
    }


def archive_stats(archive_path=None) -> dict:
    p = Path(archive_path) if archive_path else ARCHIVE_PATH
    if not p.exists():
        return {"exists": False, "total": 0}
    with db_session(p, readonly=True) as c:
        total = c.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
        oldest = c.execute("SELECT MIN(published_at) FROM articles").fetchone()[0]
        newest = c.execute("SELECT MAX(published_at) FROM articles").fetchone()[0]
    return {"exists": True, "total": total, "oldest": oldest, "newest": newest}
