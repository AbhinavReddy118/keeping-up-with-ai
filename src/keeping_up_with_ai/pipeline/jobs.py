"""
SQLite-backed persistent analysis job queue on `article_pipeline_state`.

Supports:
- Idempotent job enqueueing (never duplicates jobs or resets completed/notified work)
- Atomic job claiming (`BEGIN IMMEDIATE` + lease expiration)
- Bounded exponential-backoff retries via `RETRY_WAIT` and `next_retry_at`
- Crash recovery for abandoned `ANALYZING` jobs with expired leases
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from keeping_up_with_ai.database.connection import db_session, get_connection
from keeping_up_with_ai.pipeline.state import (
    ACTIVE_QUEUE_STAGES,
    STAGE_ANALYSIS_PENDING,
    STAGE_ANALYZED,
    STAGE_ANALYZING,
    STAGE_ENRICHED,
    STAGE_FAILED,
    STAGE_NEW,
    STAGE_RETRY_WAIT,
    STAGE_WAITING_PROVIDER,
    compute_retry_delay_seconds,
    is_infrastructure_outage_error,
    is_transient_error,
)

logger = logging.getLogger(__name__)


def enqueue_article(
    article_id: int,
    *,
    stage: str = STAGE_NEW,
    priority: int = 0,
    conn: Optional[sqlite3.Connection] = None,
    db_path: str | Path | None = None,
) -> bool:
    """
    Idempotently enqueue an article into `article_pipeline_state`.
    Returns True if a new state row was inserted, False if it already existed.
    """
    sql = """
        INSERT OR IGNORE INTO article_pipeline_state (
            article_id, stage, priority, created_at, updated_at
        ) VALUES (?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
    """
    if conn is not None:
        cur = conn.execute(sql, (article_id, stage, priority))
        return cur.rowcount > 0

    with db_session(db_path) as own_conn:
        cur = own_conn.execute(sql, (article_id, stage, priority))
        return cur.rowcount > 0


def recover_expired_leases(
    conn: Optional[sqlite3.Connection] = None,
    db_path: str | Path | None = None,
) -> int:
    """
    Reset abandoned `ANALYZING` jobs whose lease has expired back to `ANALYSIS_PENDING`.
    """
    sql = """
        UPDATE article_pipeline_state
        SET stage = ?,
            claimed_by = NULL,
            claimed_at = NULL,
            lease_expires_at = NULL,
            last_error = COALESCE(last_error, 'Recovered from expired worker lease'),
            updated_at = CURRENT_TIMESTAMP
        WHERE stage = ?
          AND lease_expires_at IS NOT NULL
          AND lease_expires_at <= CURRENT_TIMESTAMP
    """
    if conn is not None:
        cur = conn.execute(sql, (STAGE_ANALYSIS_PENDING, STAGE_ANALYZING))
        if cur.rowcount > 0:
            logger.warning("Recovered %d abandoned analysis job(s) with expired leases", cur.rowcount)
        return cur.rowcount

    with db_session(db_path) as own_conn:
        cur = own_conn.execute(sql, (STAGE_ANALYSIS_PENDING, STAGE_ANALYZING))
        if cur.rowcount > 0:
            logger.warning("Recovered %d abandoned analysis job(s) with expired leases", cur.rowcount)
        return cur.rowcount


def claim_next_analysis_job(
    worker_id: str,
    *,
    lease_seconds: int = 300,
    db_path: str | Path | None = None,
    conn: Optional[sqlite3.Connection] = None,
) -> Optional[dict[str, Any]]:
    """
    Atomically claim the highest-priority eligible analysis job using `BEGIN IMMEDIATE`.

    Eligible stages: `NEW`, `ENRICHED`, `ANALYSIS_PENDING`, `RETRY_WAIT`
    (with `next_retry_at IS NULL OR next_retry_at <= CURRENT_TIMESTAMP`),
    excluding articles that already have a completed `article_analysis` row.
    """
    own_conn = conn is None
    if own_conn:
        conn = get_connection(db_path)

    placeholders = ",".join("?" for _ in ACTIVE_QUEUE_STAGES)
    now_dt = datetime.now(timezone.utc)
    lease_until = (now_dt + timedelta(seconds=max(30, lease_seconds))).strftime("%Y-%m-%d %H:%M:%S")

    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            f"""
            SELECT a.id
            FROM articles a
            JOIN article_pipeline_state p ON a.id = p.article_id
            LEFT JOIN article_analysis an ON a.id = an.article_id
            WHERE p.stage IN ({placeholders})
              AND (p.next_retry_at IS NULL OR p.next_retry_at <= CURRENT_TIMESTAMP)
              AND (an.id IS NULL OR an.status != 'completed')
            ORDER BY
                (p.priority + MIN(10, MAX(0, CAST((julianday('now') - julianday(COALESCE(p.created_at, CURRENT_TIMESTAMP))) * 2 AS INTEGER)))) DESC,
                CASE WHEN a.published_at IS NULL OR trim(a.published_at) = '' THEN 1 ELSE 0 END,
                a.published_at DESC,
                a.id DESC
            LIMIT 1
            """,
            ACTIVE_QUEUE_STAGES,
        ).fetchone()

        if not row:
            conn.commit()
            return None

        aid = row["id"]
        # Fetch pre-claim stage so worker knows whether enrichment is still needed
        pre_state = conn.execute(
            "SELECT stage, analysis_attempts FROM article_pipeline_state WHERE article_id = ?",
            (aid,),
        ).fetchone()
        pre_stage = pre_state["stage"] if pre_state else STAGE_NEW

        upd = conn.execute(
            f"""
            UPDATE article_pipeline_state
            SET stage = ?,
                claimed_by = ?,
                claimed_at = CURRENT_TIMESTAMP,
                lease_expires_at = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE article_id = ?
              AND stage IN ({placeholders})
            """,
            (STAGE_ANALYZING, worker_id, lease_until, aid, *ACTIVE_QUEUE_STAGES),
        )
        if upd.rowcount == 0:
            conn.rollback()
            return None

        art_row = conn.execute("SELECT * FROM articles WHERE id = ?", (aid,)).fetchone()
        conn.commit()
        if not art_row:
            return None

        job = dict(art_row)
        job["pre_claim_stage"] = pre_stage
        job["analysis_attempts"] = pre_state["analysis_attempts"] if pre_state else 0
        return job
    except Exception:
        conn.rollback()
        raise
    finally:
        if own_conn:
            conn.close()


def complete_analysis_job(
    article_id: int,
    *,
    worker_id: Optional[str] = None,
    attempts: int = 1,
    conn: Optional[sqlite3.Connection] = None,
    db_path: str | Path | None = None,
) -> bool:
    """
    Mark a claimed job as `ANALYZED` and clear lease/retry metadata.
    When `worker_id` is provided, rejects stale completions if the lease was lost.
    """
    where_clause = "WHERE article_id = ?"
    params: list[Any] = [STAGE_ANALYZED, max(1, attempts), article_id]
    if worker_id is not None:
        where_clause = "WHERE article_id = ? AND stage = ? AND claimed_by = ?"
        params.extend([STAGE_ANALYZING, worker_id])

    sql = f"""
        UPDATE article_pipeline_state
        SET stage = ?,
            analysis_attempts = analysis_attempts + ?,
            claimed_by = NULL,
            claimed_at = NULL,
            lease_expires_at = NULL,
            next_retry_at = NULL,
            last_error = NULL,
            error_type = NULL,
            updated_at = CURRENT_TIMESTAMP
        {where_clause}
    """
    if conn is not None:
        cur = conn.execute(sql, params)
        return cur.rowcount > 0

    with db_session(db_path) as own_conn:
        cur = own_conn.execute(sql, params)
        return cur.rowcount > 0


def renew_analysis_lease(
    article_id: int,
    *,
    worker_id: str,
    lease_seconds: int = 300,
    conn: Optional[sqlite3.Connection] = None,
    db_path: str | Path | None = None,
) -> bool:
    """
    Extend `lease_expires_at` for an active `ANALYZING` job owned by `worker_id`.
    Returns False if the job was reclaimed by another worker (stale-worker fencing).
    """
    lease_until = (datetime.now(timezone.utc) + timedelta(seconds=max(30, lease_seconds))).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    sql = """
        UPDATE article_pipeline_state
        SET lease_expires_at = ?,
            updated_at = CURRENT_TIMESTAMP
        WHERE article_id = ? AND stage = ? AND claimed_by = ?
    """
    params = (lease_until, article_id, STAGE_ANALYZING, worker_id)
    if conn is not None:
        return conn.execute(sql, params).rowcount > 0
    with db_session(db_path) as own_conn:
        return own_conn.execute(sql, params).rowcount > 0


def fail_analysis_job(
    article_id: int,
    error: Exception | str,
    *,
    worker_id: Optional[str] = None,
    max_retries: int = 2,
    attempts: int = 1,
    base_backoff_seconds: int = 30,
    conn: Optional[sqlite3.Connection] = None,
    db_path: str | Path | None = None,
) -> Optional[str]:
    """
    Record an analysis failure and transition to `RETRY_WAIT` (if transient and within budget)
    or terminal `FAILED`. Returns the resulting stage, or None if rejected due to stale lease.
    """
    transient = is_transient_error(error) if isinstance(error, Exception) else False
    err_type = error.__class__.__name__ if isinstance(error, Exception) else "Error"
    err_msg = f"{err_type}: {error}" if isinstance(error, Exception) else str(error)

    def _apply(c: sqlite3.Connection) -> Optional[str]:
        row = c.execute(
            "SELECT stage, claimed_by, analysis_attempts FROM article_pipeline_state WHERE article_id = ?",
            (article_id,),
        ).fetchone()
        if not row:
            return None
        if worker_id is not None and (row["stage"] != STAGE_ANALYZING or row["claimed_by"] != worker_id):
            logger.warning(
                "[ARTICLE %d] Ignoring stale failure update from worker %s (owner=%s, stage=%s)",
                article_id,
                worker_id,
                row["claimed_by"],
                row["stage"],
            )
            return None

        prev_attempts = int(row["analysis_attempts"])
        infra_outage = isinstance(error, Exception) and is_infrastructure_outage_error(error)

        if infra_outage:
            # Provider outages must NOT exhaust the article's analysis-quality retry budget.
            delay = min(300, compute_retry_delay_seconds(1, base_seconds=base_backoff_seconds))
            next_retry = (datetime.now(timezone.utc) + timedelta(seconds=delay)).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            target_stage = STAGE_WAITING_PROVIDER
            new_attempts = prev_attempts
        else:
            new_attempts = prev_attempts + max(1, attempts)
            if transient and new_attempts <= max_retries:
                delay = compute_retry_delay_seconds(new_attempts, base_seconds=base_backoff_seconds)
                next_retry = (datetime.now(timezone.utc) + timedelta(seconds=delay)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                target_stage = STAGE_RETRY_WAIT
            else:
                next_retry = None
                target_stage = STAGE_FAILED

        c.execute(
            """
            UPDATE article_pipeline_state
            SET stage = ?,
                analysis_attempts = ?,
                next_retry_at = ?,
                claimed_by = NULL,
                claimed_at = NULL,
                lease_expires_at = NULL,
                last_error = ?,
                error_type = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE article_id = ?
            """,
            (target_stage, new_attempts, next_retry, err_msg, err_type, article_id),
        )
        return target_stage

    if conn is not None:
        return _apply(conn)

    with db_session(db_path) as own_conn:
        return _apply(own_conn)


def get_queue_stats(
    conn: Optional[sqlite3.Connection] = None,
    db_path: str | Path | None = None,
) -> dict[str, int]:
    """Return article counts grouped by `article_pipeline_state.stage`."""
    sql = "SELECT stage, COUNT(*) as cnt FROM article_pipeline_state GROUP BY stage"
    if conn is not None:
        rows = conn.execute(sql).fetchall()
    else:
        with db_session(db_path, readonly=True) as own_conn:
            rows = own_conn.execute(sql).fetchall()
    return {row["stage"]: int(row["cnt"]) for row in rows}
