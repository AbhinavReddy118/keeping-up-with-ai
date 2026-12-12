"""
Centralized SQLite connection management and schema initialization.

All writable connections enforce:
- `PRAGMA foreign_keys = ON` (per connection, as required by SQLite)
- `PRAGMA busy_timeout = 5000` (wait up to 5s on lock contention before failing)
- `PRAGMA journal_mode = WAL` (concurrent readers + single writer on file DBs)
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from keeping_up_with_ai.config import settings
from keeping_up_with_ai.database.migrations import apply_migrations

logger = logging.getLogger(__name__)

DEFAULT_BUSY_TIMEOUT_MS = 5000
DATABASE_PATH = settings.DATABASE_PATH


def _is_memory_db(target_path: str | Path) -> bool:
    s = str(target_path)
    return s == ":memory:" or s.startswith("file::memory:")


def get_connection(
    db_path: str | Path | None = None,
    *,
    readonly: bool = False,
    busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
    enable_wal: bool = True,
    enable_fk: bool = True,
) -> sqlite3.Connection:
    """
    Open and configure a SQLite connection with consistent PRAGMAs.

    Args:
        db_path: Target database path, `:memory:`, or None for `settings.DATABASE_PATH`.
        readonly: If True (and not `:memory:`), open in SQLite URI `?mode=ro` mode.
        busy_timeout_ms: Lock wait timeout in milliseconds.
        enable_wal: Enable WAL journal mode for file-backed writable connections.
        enable_fk: Enable foreign-key enforcement on this connection.
    """
    if db_path is not None:
        target_path = db_path
    elif DATABASE_PATH != settings.DATABASE_PATH:
        target_path = DATABASE_PATH
    else:
        target_path = settings.DATABASE_PATH
    timeout_sec = max(0.1, busy_timeout_ms / 1000.0)

    if readonly and not _is_memory_db(target_path):
        resolved = Path(str(target_path)).resolve()
        conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True, timeout=timeout_sec)
    else:
        conn = sqlite3.connect(str(target_path), timeout=timeout_sec)

    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")

    if enable_fk:
        conn.execute("PRAGMA foreign_keys = ON")

    if enable_wal and not readonly and not _is_memory_db(target_path):
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        except sqlite3.OperationalError as exc:
            logger.debug("WAL mode unavailable for %s: %s", target_path, exc)

    return conn


@contextmanager
def db_session(
    db_path: str | Path | None = None,
    *,
    readonly: bool = False,
    busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
) -> Iterator[sqlite3.Connection]:
    """
    Context manager that opens a configured connection, commits on success
    (for writable sessions), rolls back on error, and always closes the connection.
    """
    conn = get_connection(
        db_path=db_path,
        readonly=readonly,
        busy_timeout_ms=busy_timeout_ms,
    )
    try:
        yield conn
        if not readonly:
            conn.commit()
    except Exception:
        if not readonly:
            conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> None:
    """Initialize the SQLite database schema and apply any pending migrations."""
    if db_path is not None:
        target_path = db_path
    elif DATABASE_PATH != settings.DATABASE_PATH:
        target_path = DATABASE_PATH
    else:
        target_path = settings.DATABASE_PATH
    with db_session(target_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS articles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                link TEXT UNIQUE NOT NULL,
                summary TEXT,
                source TEXT NOT NULL,
                published_at TEXT,
                raw_content TEXT,
                content TEXT,
                enrichment_status TEXT DEFAULT 'pending',
                enrichment_error TEXT,
                enriched_at TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        # Backwards-compatible column check for pre-migration DBs
        cursor.execute("PRAGMA table_info(articles)")
        existing_cols = {row["name"] for row in cursor.fetchall()}
        migration_cols = [
            ("content", "TEXT"),
            ("enrichment_status", "TEXT DEFAULT 'pending'"),
            ("enrichment_error", "TEXT"),
            ("enriched_at", "TIMESTAMP"),
        ]
        for col_name, col_def in migration_cols:
            if col_name not in existing_cols:
                cursor.execute(f"ALTER TABLE articles ADD COLUMN {col_name} {col_def}")

        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_articles_enrichment_status ON articles(enrichment_status)"
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS article_analysis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                article_id INTEGER NOT NULL UNIQUE,
                relevance_score REAL,
                summary TEXT,
                key_points TEXT,
                topics TEXT,
                technologies TEXT,
                companies TEXT,
                people TEXT,
                models TEXT,
                event_type TEXT,
                novelty TEXT,
                confidence REAL,
                entities TEXT,
                prompt_version TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                raw_response TEXT,
                status TEXT NOT NULL,
                error_type TEXT,
                error_message TEXT,
                attempts INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(article_id) REFERENCES articles(id)
            )
            """
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_article_analysis_status ON article_analysis(status)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_article_analysis_article_id ON article_analysis(article_id)"
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS source_state (
                source_name TEXT PRIMARY KEY,
                url TEXT NOT NULL,
                tier TEXT NOT NULL DEFAULT 'tier2',
                poll_interval_seconds INTEGER NOT NULL,
                last_polled_at TIMESTAMP,
                last_success_at TIMESTAMP,
                consecutive_failures INTEGER NOT NULL DEFAULT 0,
                next_due_at TIMESTAMP NOT NULL,
                etag TEXT,
                last_modified TEXT,
                last_error TEXT
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS article_pipeline_state (
                article_id INTEGER PRIMARY KEY,
                stage TEXT NOT NULL DEFAULT 'NEW',
                laya_status TEXT,
                laya_prediction TEXT,
                laya_metadata TEXT,
                enrichment_attempts INTEGER NOT NULL DEFAULT 0,
                analysis_attempts INTEGER NOT NULL DEFAULT 0,
                notification_attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(article_id) REFERENCES articles(id)
            )
            """
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_article_pipeline_stage ON article_pipeline_state(stage)"
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS article_deliveries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                article_id INTEGER NOT NULL UNIQUE,
                channel TEXT NOT NULL DEFAULT 'telegram',
                score REAL,
                sent_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                status TEXT NOT NULL,
                FOREIGN KEY(article_id) REFERENCES articles(id)
            )
            """
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_article_deliveries_article_id ON article_deliveries(article_id)"
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS monitor_heartbeat (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                last_heartbeat TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                status TEXT NOT NULL DEFAULT 'running',
                pid INTEGER,
                started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS arxiv_selection_log (
                article_id INTEGER PRIMARY KEY,
                selected_date TEXT NOT NULL,
                score REAL NOT NULL,
                announce_type TEXT,
                promoted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(article_id) REFERENCES articles(id)
            )
            """
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_arxiv_selection_date ON arxiv_selection_log(selected_date)"
        )

        conn.commit()
        apply_migrations(conn, db_path=target_path)
