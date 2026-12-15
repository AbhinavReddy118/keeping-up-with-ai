"""
SQLite-backed persistent event-analysis job queue on `event_analysis`.

Supports:
- Idempotent job enqueueing & automatic staleness invalidation on evidence change
- Atomic `BEGIN IMMEDIATE` job claiming with priority & lease expiration
- Stale-worker fencing via `(claimed_by, queued_evidence_fingerprint)`
- Lease renewal during slow local inference & bounded exponential-backoff retries
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from keeping_up_with_ai.database.connection import db_session, get_connection
from keeping_up_with_ai.pipeline.state import compute_retry_delay_seconds, is_transient_error

logger = logging.getLogger(__name__)

EVENT_STAGE_PENDING = "PENDING"
EVENT_STAGE_STALE = "STALE"
EVENT_STAGE_ANALYZING = "ANALYZING"
EVENT_STAGE_COMPLETED = "COMPLETED"
EVENT_STAGE_RETRY_WAIT = "RETRY_WAIT"
EVENT_STAGE_FAILED = "FAILED"

ELIGIBLE_EVENT_STAGES = (EVENT_STAGE_PENDING, EVENT_STAGE_STALE, EVENT_STAGE_RETRY_WAIT)


def compute_event_evidence_fingerprint(
    conn: sqlite3.Connection,
    event_id: int,
) -> Optional[tuple[str, str, Optional[int]]]:
    """
    Compute `(evidence_text, sha256_fingerprint, representative_article_id)` for `event_id`
    from current `events` and `event_articles` rows. Returns None if no member articles exist.
    """
    ev = conn.execute(
        "SELECT id, representative_article_id FROM events WHERE id = ?",
        (event_id,),
    ).fetchone()
    if not ev:
        return None

    rep_id = ev["representative_article_id"]
    members = [
        dict(r)
        for r in conn.execute(
            """
            SELECT a.id, a.title, a.summary, a.content, a.source, a.content_fingerprint
            FROM event_articles ea
            JOIN articles a ON ea.article_id = a.id
            WHERE ea.event_id = ?
            ORDER BY (a.id = COALESCE(?, a.id)) DESC, a.id ASC
            """,
            (event_id, rep_id),
        ).fetchall()
    ]
    if not members:
        return None

    lines: list[str] = []
    for idx, m in enumerate(members[:5], start=1):
        src = str(m.get("source") or "Unknown")
        title = str(m.get("title") or "").strip()
        body = str(m.get("content") or m.get("summary") or "").strip()[:450]
        lines.append(f"[Source {idx} - {src}]: {title}. {body}")

    evidence_text = "\n".join(lines)[:2400]
    fp_raw = f"{event_id}|{len(members)}|" + "|".join(
        f"{m['id']}:{m.get('content_fingerprint') or m['title']}" for m in members[:5]
    )
    fp = hashlib.sha256(fp_raw.encode("utf-8")).hexdigest()
    return evidence_text, fp, int(members[0]["id"])


def enqueue_or_refresh_event_job(
    event_id: int,
    *,
    priority: int = 0,
    conn: Optional[sqlite3.Connection] = None,
    db_path: str | Path | None = None,
) -> str:
    """
    Ensure `event_id` has an `event_analysis` job row.
    - If missing, inserts `PENDING`.
    - If existing and `evidence_fingerprint != current_fp`, marks `STALE` for reanalysis.
    - If unchanged and `COMPLETED`, leaves untouched.
    Returns resulting stage (`PENDING`, `STALE`, `COMPLETED`, or `EMPTY`).
    """
    def _run(c: sqlite3.Connection) -> str:
        ev_info = compute_event_evidence_fingerprint(c, event_id)
        if ev_info is None:
            return "EMPTY"
        _, current_fp, rep_id = ev_info

        row = c.execute(
            "SELECT id, stage, evidence_fingerprint FROM event_analysis WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        if not row:
            c.execute(
                """
                INSERT INTO event_analysis (
                    event_id, representative_article_id, evidence_fingerprint,
                    status, stage, priority, queued_evidence_fingerprint,
                    summary, analyzed_at, updated_at
                ) VALUES (?, ?, '', 'pending', ?, ?, ?, '', NULL, CURRENT_TIMESTAMP)
                """,
                (event_id, rep_id, EVENT_STAGE_PENDING, priority, current_fp),
            )
            return EVENT_STAGE_PENDING

        if row["evidence_fingerprint"] != current_fp:
            c.execute(
                """
                UPDATE event_analysis
                SET representative_article_id = ?,
                    queued_evidence_fingerprint = ?,
                    status = 'stale',
                    stage = ?,
                    next_retry_at = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE event_id = ?
                """,
                (rep_id, current_fp, EVENT_STAGE_STALE, event_id),
            )
            return EVENT_STAGE_STALE

        return str(row["stage"])

    if conn is not None:
        return _run(conn)
    with db_session(db_path) as own_conn:
        return _run(own_conn)


def invalidate_events_for_article(
    article_id: int,
    *,
    conn: Optional[sqlite3.Connection] = None,
    db_path: str | Path | None = None,
) -> int:
    """Mark any `event_analysis` rows containing `article_id` as `STALE` if evidence changed."""
    def _run(c: sqlite3.Connection) -> int:
        eids = [
            int(r["event_id"])
            for r in c.execute(
                "SELECT event_id FROM event_articles WHERE article_id = ?",
                (article_id,),
            ).fetchall()
        ]
        changed = 0
        for eid in eids:
            if enqueue_or_refresh_event_job(eid, conn=c) == EVENT_STAGE_STALE:
                changed += 1
        return changed

    if conn is not None:
        return _run(conn)
    with db_session(db_path) as own_conn:
        return _run(own_conn)


def recover_expired_event_leases(
    *,
    conn: Optional[sqlite3.Connection] = None,
    db_path: str | Path | None = None,
) -> int:
    """Reset abandoned `ANALYZING` event jobs whose lease expired back to `PENDING`."""
    sql = """
        UPDATE event_analysis
        SET stage = ?,
            status = 'pending',
            claimed_by = NULL,
            claimed_at = NULL,
            lease_expires_at = NULL,
            last_error = COALESCE(last_error, 'Recovered from expired event worker lease'),
            updated_at = CURRENT_TIMESTAMP
        WHERE stage = ?
          AND lease_expires_at IS NOT NULL
          AND lease_expires_at <= CURRENT_TIMESTAMP
    """
    if conn is not None:
        return conn.execute(sql, (EVENT_STAGE_PENDING, EVENT_STAGE_ANALYZING)).rowcount
    with db_session(db_path) as own_conn:
        return own_conn.execute(sql, (EVENT_STAGE_PENDING, EVENT_STAGE_ANALYZING)).rowcount


def claim_next_event_job(
    worker_id: str,
    *,
    lease_seconds: int = 300,
    db_path: str | Path | None = None,
) -> Optional[dict[str, Any]]:
    """Atomically claim the highest-priority eligible event job using `BEGIN IMMEDIATE`."""
    conn = get_connection(db_path)
    now_dt = datetime.now(timezone.utc)
    lease_until = (now_dt + timedelta(seconds=max(30, lease_seconds))).strftime("%Y-%m-%d %H:%M:%S")
    placeholders = ",".join("?" for _ in ELIGIBLE_EVENT_STAGES)

    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            f"""
            SELECT ea.event_id, ea.stage, ea.attempts, ea.queued_evidence_fingerprint,
                   e.event_title, e.source_count, e.last_seen_at
            FROM event_analysis ea
            JOIN events e ON ea.event_id = e.id
            WHERE ea.stage IN ({placeholders})
              AND COALESCE(e.status, 'active') != 'archived'
              AND (ea.next_retry_at IS NULL OR ea.next_retry_at <= CURRENT_TIMESTAMP)
            ORDER BY ea.priority DESC, e.source_count DESC, e.last_seen_at DESC, ea.event_id DESC
            LIMIT 1
            """,
            ELIGIBLE_EVENT_STAGES,
        ).fetchone()
        if not row:
            conn.commit()
            return None

        eid = int(row["event_id"])
        cur = conn.execute(
            f"""
            UPDATE event_analysis
            SET stage = ?,
                claimed_by = ?,
                claimed_at = CURRENT_TIMESTAMP,
                lease_expires_at = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE event_id = ? AND stage IN ({placeholders})
            """,
            (EVENT_STAGE_ANALYZING, worker_id, lease_until, eid, *ELIGIBLE_EVENT_STAGES),
        )
        if cur.rowcount == 0:
            conn.rollback()
            return None
        conn.commit()
        return dict(row)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def renew_event_lease(
    event_id: int,
    *,
    worker_id: str,
    lease_seconds: int = 300,
    db_path: str | Path | None = None,
) -> bool:
    """Extend lease for an active `ANALYZING` event job owned by `worker_id`."""
    lease_until = (datetime.now(timezone.utc) + timedelta(seconds=max(30, lease_seconds))).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    with db_session(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE event_analysis
            SET lease_expires_at = ?, updated_at = CURRENT_TIMESTAMP
            WHERE event_id = ? AND stage = ? AND claimed_by = ?
            """,
            (lease_until, event_id, EVENT_STAGE_ANALYZING, worker_id),
        )
        return cur.rowcount > 0


def fail_event_job(
    event_id: int,
    error: Exception | str,
    *,
    worker_id: str,
    max_retries: int = 2,
    db_path: str | Path | None = None,
) -> str:
    """Record event analysis failure with bounded exponential backoff or permanent `FAILED`."""
    transient = True if isinstance(error, str) else is_transient_error(error)
    err_msg = str(error)[:400]
    err_type = type(error).__name__ if not isinstance(error, str) else "RuntimeError"

    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT attempts, stage, claimed_by FROM event_analysis WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        if not row or row["stage"] != EVENT_STAGE_ANALYZING or row["claimed_by"] != worker_id:
            return str(row["stage"]) if row else EVENT_STAGE_FAILED

        new_attempts = int(row["attempts"] or 0) + 1
        if transient and new_attempts <= max_retries:
            delay = compute_retry_delay_seconds(new_attempts)
            next_retry = (datetime.now(timezone.utc) + timedelta(seconds=delay)).strftime("%Y-%m-%d %H:%M:%S")
            new_stage = EVENT_STAGE_RETRY_WAIT
            new_status = "pending"
        else:
            next_retry = None
            new_stage = EVENT_STAGE_FAILED
            new_status = "failed"

        conn.execute(
            """
            UPDATE event_analysis
            SET stage = ?,
                status = ?,
                attempts = ?,
                claimed_by = NULL,
                claimed_at = NULL,
                lease_expires_at = NULL,
                next_retry_at = ?,
                last_error = ?,
                error_type = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE event_id = ? AND claimed_by = ?
            """,
            (new_stage, new_status, new_attempts, next_retry, err_msg, err_type, event_id, worker_id),
        )
        return new_stage
