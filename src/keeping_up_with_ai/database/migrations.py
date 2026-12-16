"""
Versioned SQLite schema migrations for Keeping Up With AI V2.

Design goals:
- Idempotent and repeatable (tracks applied versions in `schema_migrations`).
- Preserves existing valid records and never silently discards orphaned rows.
- Backs up existing non-empty database files before applying pending migrations.
- Verifies SQLite integrity and foreign-key consistency after migrations.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

CHILD_TABLES = (
    "article_pipeline_state",
    "article_analysis",
    "article_deliveries",
    "arxiv_selection_log",
)


def _ensure_migrations_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def _applied_versions(conn: sqlite3.Connection) -> set[int]:
    _ensure_migrations_table(conn)
    rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
    return {int(row[0]) for row in rows}


def _backup_before_migration(db_path: str | Path, target_version: int) -> OptionalPath:
    """Create a consistent SQLite backup if `db_path` is an existing non-empty file."""
    path_str = str(db_path)
    if path_str == ":memory:" or path_str.startswith("file::memory:"):
        return None
    p = Path(path_str)
    if not p.exists() or p.stat().st_size == 0:
        return None

    backup_path = p.with_name(f"{p.name}.pre_migration_v{target_version}.bak")
    if backup_path.exists():
        return backup_path

    src = sqlite3.connect(f"file:{p.resolve()}?mode=ro", uri=True)
    dst = sqlite3.connect(str(backup_path))
    try:
        with dst:
            src.backup(dst)
        logger.info("Created pre-migration backup at %s", backup_path)
        return backup_path
    finally:
        src.close()
        dst.close()


OptionalPath = Path | None


def _migration_001_queue_and_delivery_columns(conn: sqlite3.Connection) -> None:
    """Extend `article_pipeline_state` and `article_deliveries` for persistent job queue & delivery tracking."""
    existing_state_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(article_pipeline_state)").fetchall()
    }
    state_additions = [
        ("priority", "INTEGER NOT NULL DEFAULT 0"),
        ("next_retry_at", "TIMESTAMP"),
        ("claimed_by", "TEXT"),
        ("claimed_at", "TIMESTAMP"),
        ("lease_expires_at", "TIMESTAMP"),
        ("error_type", "TEXT"),
    ]
    for col_name, col_def in state_additions:
        if col_name not in existing_state_cols:
            conn.execute(f"ALTER TABLE article_pipeline_state ADD COLUMN {col_name} {col_def}")

    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_article_pipeline_queue
        ON article_pipeline_state(stage, next_retry_at, priority DESC)
        """
    )

    existing_delivery_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(article_deliveries)").fetchall()
    }
    delivery_additions = [
        ("error_message", "TEXT"),
        ("updated_at", "TIMESTAMP"),
    ]
    for col_name, col_def in delivery_additions:
        if col_name not in existing_delivery_cols:
            conn.execute(f"ALTER TABLE article_deliveries ADD COLUMN {col_name} {col_def}")


def _migration_002_orphan_audit_and_fk_repair(conn: sqlite3.Connection) -> None:
    """
    Detect any historical orphaned child rows (where `article_id` is missing from `articles`),
    archive them into `orphaned_records_audit`, and remove them from child tables so
    `PRAGMA foreign_key_check` passes cleanly without losing historical evidence.
    """
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS orphaned_records_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_table TEXT NOT NULL,
            original_article_id INTEGER,
            payload_json TEXT NOT NULL,
            detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    for table in CHILD_TABLES:
        cols = [row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()]
        orphans = conn.execute(
            f"SELECT * FROM {table} WHERE article_id NOT IN (SELECT id FROM articles)"
        ).fetchall()
        if not orphans:
            continue

        for row in orphans:
            payload = {cols[idx]: row[idx] for idx in range(len(cols))}
            conn.execute(
                """
                INSERT INTO orphaned_records_audit (source_table, original_article_id, payload_json)
                VALUES (?, ?, ?)
                """,
                (table, payload.get("article_id"), json.dumps(payload, default=str)),
            )
        conn.execute(f"DELETE FROM {table} WHERE article_id NOT IN (SELECT id FROM articles)")
        logger.warning(
            "Archived and repaired %d orphaned row(s) in %s -> orphaned_records_audit",
            len(orphans),
            table,
        )


def _migration_003_ingestion_dedup_and_provenance(conn: sqlite3.Connection) -> None:
    """Add source metadata columns, persistent dedup/quality columns, indexes, and duplicate_relations."""
    existing_src_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(source_state)").fetchall()
    }
    for col_name, col_def in [
        ("source_id", "TEXT"),
        ("category", "TEXT DEFAULT 'other'"),
        ("priority", "INTEGER NOT NULL DEFAULT 50"),
        ("extraction_strategy", "TEXT DEFAULT 'rss_or_scrape'"),
        ("timeout_seconds", "REAL NOT NULL DEFAULT 15.0"),
        ("last_http_status", "INTEGER"),
    ]:
        if col_name not in existing_src_cols:
            conn.execute(f"ALTER TABLE source_state ADD COLUMN {col_name} {col_def}")

    existing_art_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(articles)").fetchall()
    }
    for col_name, col_def in [
        ("canonical_url", "TEXT"),
        ("source_entry_id", "TEXT"),
        ("content_fingerprint", "TEXT"),
        ("title_fingerprint", "TEXT"),
        ("quality_status", "TEXT DEFAULT 'accepted'"),
        ("quality_reason", "TEXT"),
    ]:
        if col_name not in existing_art_cols:
            conn.execute(f"ALTER TABLE articles ADD COLUMN {col_name} {col_def}")

    conn.execute("CREATE INDEX IF NOT EXISTS idx_articles_canonical_url ON articles(canonical_url)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_articles_content_fp ON articles(content_fingerprint)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_articles_title_fp ON articles(title_fingerprint)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_articles_source_entry ON articles(source, source_entry_id)")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS duplicate_relations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            article_id INTEGER,
            duplicate_of_article_id INTEGER NOT NULL,
            match_type TEXT NOT NULL,
            similarity_score REAL,
            source TEXT,
            candidate_link TEXT,
            candidate_title TEXT,
            suppressed INTEGER NOT NULL DEFAULT 1,
            detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(duplicate_of_article_id) REFERENCES articles(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_dup_rel_target ON duplicate_relations(duplicate_of_article_id)"
    )


def _migration_004_embeddings_and_events(conn: sqlite3.Connection) -> None:
    """Add persistent `article_embeddings`, `events`, and `event_articles` tables."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS article_embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            article_id INTEGER NOT NULL,
            model_name TEXT NOT NULL,
            model_revision TEXT NOT NULL,
            input_prep_version TEXT NOT NULL,
            input_fingerprint TEXT NOT NULL,
            embedding_dim INTEGER NOT NULL,
            vector_blob BLOB NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(article_id, model_name, model_revision, input_prep_version),
            FOREIGN KEY(article_id) REFERENCES articles(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_article_embeddings_aid ON article_embeddings(article_id)")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            representative_article_id INTEGER,
            event_title TEXT NOT NULL,
            centroid_blob BLOB,
            embedding_dim INTEGER,
            model_name TEXT,
            model_revision TEXT,
            primary_org TEXT,
            primary_model TEXT,
            first_seen_at TEXT,
            last_seen_at TEXT,
            article_count INTEGER NOT NULL DEFAULT 1,
            source_count INTEGER NOT NULL DEFAULT 1,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(representative_article_id) REFERENCES articles(id) ON DELETE SET NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_events_status_last_seen ON events(status, last_seen_at)")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS event_articles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id INTEGER NOT NULL,
            article_id INTEGER NOT NULL UNIQUE,
            assignment_similarity REAL,
            assignment_reason TEXT,
            algorithm_version TEXT NOT NULL DEFAULT '1.0',
            assigned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(event_id) REFERENCES events(id) ON DELETE CASCADE,
            FOREIGN KEY(article_id) REFERENCES articles(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_event_articles_event_id ON event_articles(event_id)")


def _migration_005_relevance_and_selective_inference(conn: sqlite3.Connection) -> None:
    """Add persistent `article_relevance`, `event_relevance`, `inference_decisions`, and `user_feedback`."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS article_relevance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            article_id INTEGER NOT NULL,
            model_id TEXT NOT NULL,
            model_version TEXT NOT NULL,
            input_fingerprint TEXT NOT NULL,
            predicted_label TEXT NOT NULL,
            relevance_score REAL NOT NULL,
            confidence REAL NOT NULL,
            importance_score REAL NOT NULL,
            importance_label TEXT NOT NULL,
            decision_reason TEXT,
            predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(article_id, model_id, model_version),
            FOREIGN KEY(article_id) REFERENCES articles(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_article_relevance_aid ON article_relevance(article_id)")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS event_relevance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id INTEGER NOT NULL UNIQUE,
            evidence_version TEXT NOT NULL,
            model_version TEXT NOT NULL,
            aggregated_relevance REAL NOT NULL,
            importance_score REAL NOT NULL,
            decided_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(event_id) REFERENCES events(id) ON DELETE CASCADE
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS inference_decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            article_id INTEGER NOT NULL UNIQUE,
            event_id INTEGER,
            proposed_decision TEXT NOT NULL,
            applied_decision TEXT NOT NULL,
            decision_reason TEXT,
            policy_version TEXT NOT NULL,
            model_id TEXT NOT NULL,
            model_version TEXT NOT NULL,
            shadow_mode INTEGER NOT NULL DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(article_id) REFERENCES articles(id) ON DELETE CASCADE,
            FOREIGN KEY(event_id) REFERENCES events(id) ON DELETE SET NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_inference_decisions_proposed ON inference_decisions(proposed_decision)")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            article_id INTEGER NOT NULL,
            feedback_type TEXT NOT NULL,
            notes TEXT DEFAULT '',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(article_id) REFERENCES articles(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_user_feedback_aid ON user_feedback(article_id)")


def _migration_006_llm_routing_quota_and_cache(conn: sqlite3.Connection) -> None:
    """Add `provider_usage`, `provider_health`, `inference_attempts`, and `inference_cache`."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS provider_usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            provider_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            window_type TEXT NOT NULL,
            window_key TEXT NOT NULL,
            reserved_requests INTEGER NOT NULL DEFAULT 0,
            completed_requests INTEGER NOT NULL DEFAULT 0,
            reserved_tokens INTEGER NOT NULL DEFAULT 0,
            actual_tokens INTEGER NOT NULL DEFAULT 0,
            unknown_usage_count INTEGER NOT NULL DEFAULT 0,
            exhausted INTEGER NOT NULL DEFAULT 0,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(provider_id, model_id, window_type, window_key)
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS provider_health (
            provider_id TEXT PRIMARY KEY,
            circuit_state TEXT NOT NULL DEFAULT 'CLOSED',
            consecutive_failures INTEGER NOT NULL DEFAULT 0,
            cooldown_until TEXT,
            last_error_type TEXT,
            last_error_message TEXT,
            last_success_at TEXT,
            avg_latency_ms REAL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS inference_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            article_id INTEGER,
            provider_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            routing_reason TEXT NOT NULL,
            status TEXT NOT NULL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            tokens_estimated INTEGER NOT NULL DEFAULT 0,
            latency_ms REAL,
            error_type TEXT,
            error_message TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(article_id) REFERENCES articles(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_inference_attempts_aid ON inference_attempts(article_id)")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS inference_cache (
            cache_key TEXT PRIMARY KEY,
            article_id INTEGER,
            evidence_fingerprint TEXT NOT NULL,
            task_id TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            schema_version TEXT NOT NULL,
            provider_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            result_json TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(article_id) REFERENCES articles(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_inference_cache_aid ON inference_cache(article_id)")


def _migration_007_event_intelligence(conn: sqlite3.Connection) -> None:
    """Add `event_analysis`, `event_deliveries`, and `user_preferences` for Phase 4."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS event_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id INTEGER NOT NULL UNIQUE,
            representative_article_id INTEGER,
            evidence_fingerprint TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'completed',
            summary TEXT NOT NULL,
            why_it_matters TEXT,
            key_points_json TEXT NOT NULL DEFAULT '[]',
            topics_json TEXT NOT NULL DEFAULT '[]',
            technologies_json TEXT NOT NULL DEFAULT '[]',
            models_json TEXT NOT NULL DEFAULT '[]',
            event_type TEXT NOT NULL DEFAULT 'unknown',
            novelty TEXT NOT NULL DEFAULT 'unknown',
            importance_score REAL NOT NULL DEFAULT 0.5,
            provider_id TEXT,
            model_id TEXT,
            prompt_version TEXT,
            analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(event_id) REFERENCES events(id) ON DELETE CASCADE,
            FOREIGN KEY(representative_article_id) REFERENCES articles(id) ON DELETE SET NULL
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS event_deliveries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id INTEGER NOT NULL,
            channel TEXT NOT NULL DEFAULT 'telegram',
            score REAL,
            status TEXT NOT NULL,
            message_preview TEXT,
            error_message TEXT,
            sent_at TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(event_id, channel),
            FOREIGN KEY(event_id) REFERENCES events(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_event_deliveries_status ON event_deliveries(status)")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_preferences (
            id INTEGER PRIMARY KEY CHECK(id = 1),
            preferred_topics_json TEXT NOT NULL DEFAULT '[]',
            min_importance_score REAL NOT NULL DEFAULT 0.6,
            digest_max_events INTEGER NOT NULL DEFAULT 5,
            digest_enabled INTEGER NOT NULL DEFAULT 1,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def _migration_008_event_analysis_jobs(conn: sqlite3.Connection) -> None:
    """Extend `event_analysis` with persistent job-queue columns for leases, retries, and staleness."""
    existing = {row[1] for row in conn.execute("PRAGMA table_info(event_analysis)").fetchall()}
    for col_name, col_def in [
        ("stage", "TEXT NOT NULL DEFAULT 'PENDING'"),
        ("priority", "INTEGER NOT NULL DEFAULT 0"),
        ("attempts", "INTEGER NOT NULL DEFAULT 0"),
        ("claimed_by", "TEXT"),
        ("claimed_at", "TEXT"),
        ("lease_expires_at", "TEXT"),
        ("next_retry_at", "TEXT"),
        ("last_error", "TEXT"),
        ("error_type", "TEXT"),
        ("queued_evidence_fingerprint", "TEXT"),
    ]:
        if col_name not in existing:
            conn.execute(f"ALTER TABLE event_analysis ADD COLUMN {col_name} {col_def}")

    # Backfill already-completed Phase 4 rows so they are not reprocessed unnecessarily
    conn.execute(
        "UPDATE event_analysis SET stage = 'COMPLETED' WHERE status = 'completed' AND stage = 'PENDING'"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_event_analysis_stage ON event_analysis(stage, next_retry_at)"
    )


def _migration_009_recluster_versioning(conn: sqlite3.Connection) -> None:
    """Add `clustering_runs`, `event_recluster_map`, and `events.clustering_run_id`."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS clustering_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_uuid TEXT NOT NULL UNIQUE,
            algorithm_version TEXT NOT NULL,
            model_name TEXT NOT NULL,
            model_revision TEXT NOT NULL,
            similarity_threshold REAL NOT NULL,
            rep_min_similarity REAL NOT NULL,
            window_hours INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'staged',
            article_count INTEGER NOT NULL DEFAULT 0,
            event_count INTEGER NOT NULL DEFAULT 0,
            largest_cluster_size INTEGER NOT NULL DEFAULT 0,
            notes TEXT DEFAULT '',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            promoted_at TIMESTAMP
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS event_recluster_map (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            old_event_id INTEGER,
            new_event_id INTEGER NOT NULL,
            article_id INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(run_id) REFERENCES clustering_runs(id) ON DELETE CASCADE,
            FOREIGN KEY(article_id) REFERENCES articles(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_recluster_map_run ON event_recluster_map(run_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_recluster_map_old ON event_recluster_map(old_event_id)")

    existing_ev = {row[1] for row in conn.execute("PRAGMA table_info(events)").fetchall()}
    if "clustering_run_id" not in existing_ev:
        conn.execute("ALTER TABLE events ADD COLUMN clustering_run_id INTEGER")


MIGRATIONS: list[tuple[int, str, Callable[[sqlite3.Connection], None]]] = [
    (1, "001_pipeline_queue_and_delivery_columns", _migration_001_queue_and_delivery_columns),
    (2, "002_orphan_audit_and_fk_repair", _migration_002_orphan_audit_and_fk_repair),
    (3, "003_ingestion_dedup_and_provenance", _migration_003_ingestion_dedup_and_provenance),
    (4, "004_embeddings_and_events", _migration_004_embeddings_and_events),
    (5, "005_relevance_and_selective_inference", _migration_005_relevance_and_selective_inference),
    (6, "006_llm_routing_quota_and_cache", _migration_006_llm_routing_quota_and_cache),
    (7, "007_event_intelligence", _migration_007_event_intelligence),
    (8, "008_event_analysis_jobs", _migration_008_event_analysis_jobs),
    (9, "009_recluster_versioning", _migration_009_recluster_versioning),
]


def backfill_article_fingerprints(conn: sqlite3.Connection, batch_size: int = 500) -> int:
    """
    Safely backfill `canonical_url`, `title_fingerprint`, and `content_fingerprint`
    for historical rows where `canonical_url IS NULL`. Never deletes duplicates.
    """
    from keeping_up_with_ai.processing.canonicalization import canonicalize_url
    from keeping_up_with_ai.processing.fingerprinting import (
        compute_content_fingerprint,
        compute_title_fingerprint,
    )

    updated = 0
    while True:
        rows = conn.execute(
            """
            SELECT id, title, link, summary, content
            FROM articles
            WHERE canonical_url IS NULL
            LIMIT ?
            """,
            (batch_size,),
        ).fetchall()
        if not rows:
            break

        for row in rows:
            c_url = canonicalize_url(row["link"])
            t_fp = compute_title_fingerprint(row["title"])
            body = row["content"] if row["content"] else row["summary"]
            c_fp = compute_content_fingerprint(row["title"], body)
            conn.execute(
                """
                UPDATE articles
                SET canonical_url = ?,
                    title_fingerprint = ?,
                    content_fingerprint = ?
                WHERE id = ?
                """,
                (c_url or row["link"], t_fp or None, c_fp or None, row["id"]),
            )
            updated += 1
        conn.commit()
    return updated


def verify_database_integrity(conn: sqlite3.Connection) -> dict:
    """Run read-only SQLite integrity and foreign-key checks."""
    ic = conn.execute("PRAGMA integrity_check").fetchone()[0]
    fk_rows = conn.execute("PRAGMA foreign_key_check").fetchall()
    return {
        "integrity_check": ic,
        "foreign_key_violations": [tuple(r) for r in fk_rows],
        "ok": ic == "ok" and len(fk_rows) == 0,
    }


def apply_migrations(conn: sqlite3.Connection, db_path: str | Path | None = None) -> list[int]:
    """Apply all pending migrations inside a transaction and verify integrity."""
    applied = _applied_versions(conn)
    pending = [(v, name, fn) for (v, name, fn) in MIGRATIONS if v not in applied]
    if not pending:
        return []

    if db_path is not None:
        _backup_before_migration(db_path, pending[-1][0])

    newly_applied: list[int] = []
    for version, name, fn in pending:
        fn(conn)
        conn.execute(
            "INSERT INTO schema_migrations (version, name) VALUES (?, ?)",
            (version, name),
        )
        newly_applied.append(version)

    conn.commit()
    report = verify_database_integrity(conn)
    if not report["ok"]:
        raise RuntimeError(f"Post-migration integrity verification failed: {report}")
    return newly_applied
