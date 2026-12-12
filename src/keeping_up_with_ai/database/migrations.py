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


MIGRATIONS: list[tuple[int, str, Callable[[sqlite3.Connection], None]]] = [
    (1, "001_pipeline_queue_and_delivery_columns", _migration_001_queue_and_delivery_columns),
    (2, "002_orphan_audit_and_fk_repair", _migration_002_orphan_audit_and_fk_repair),
]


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
