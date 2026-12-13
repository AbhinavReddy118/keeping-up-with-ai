"""
Event lifecycle state constants and activity-window transitions.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

EVENT_PROVISIONAL = "provisional"
EVENT_ACTIVE = "active"
EVENT_INACTIVE = "inactive"
EVENT_ARCHIVED = "archived"


def refresh_event_lifecycles(
    conn: sqlite3.Connection,
    *,
    active_window_hours: int = 96,
    now: datetime | None = None,
) -> int:
    """
    Mark active/provisional events whose `last_seen_at` is older than
    `active_window_hours` as `inactive`. Returns updated row count.
    """
    ref_now = now or datetime.now(timezone.utc)
    cutoff = (ref_now - timedelta(hours=max(1, int(active_window_hours)))).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    cur = conn.execute(
        """
        UPDATE events
        SET status = ?, updated_at = CURRENT_TIMESTAMP
        WHERE status IN (?, ?)
          AND last_seen_at IS NOT NULL
          AND last_seen_at < ?
        """,
        (EVENT_INACTIVE, EVENT_ACTIVE, EVENT_PROVISIONAL, cutoff),
    )
    return cur.rowcount
