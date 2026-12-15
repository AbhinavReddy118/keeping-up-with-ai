"""
SQLite-backed user personalization preferences for event ranking and Telegram digests.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from keeping_up_with_ai.database.connection import db_session


@dataclass
class UserPreferences:
    preferred_topics: list[str] = field(default_factory=list)
    min_importance_score: float = 0.60
    digest_max_events: int = 5
    digest_enabled: bool = True

    def normalized(self) -> "UserPreferences":
        clean_topics = []
        seen = set()
        for t in self.preferred_topics:
            tok = str(t or "").strip().lower()
            if tok and tok not in seen:
                seen.add(tok)
                clean_topics.append(tok)
        return UserPreferences(
            preferred_topics=clean_topics[:20],
            min_importance_score=round(max(0.0, min(1.0, float(self.min_importance_score))), 2),
            digest_max_events=max(1, min(20, int(self.digest_max_events))),
            digest_enabled=bool(self.digest_enabled),
        )


def get_user_preferences(db_path: str | Path | None = None) -> UserPreferences:
    """Load user preferences from SQLite, returning safe defaults if unset."""
    try:
        with db_session(db_path, readonly=True) as conn:
            row = conn.execute(
                """
                SELECT preferred_topics_json, min_importance_score, digest_max_events, digest_enabled
                FROM user_preferences WHERE id = 1
                """
            ).fetchone()
            if not row:
                return UserPreferences()
            topics = json.loads(row["preferred_topics_json"] or "[]")
            return UserPreferences(
                preferred_topics=list(topics) if isinstance(topics, list) else [],
                min_importance_score=float(row["min_importance_score"]),
                digest_max_events=int(row["digest_max_events"]),
                digest_enabled=bool(row["digest_enabled"]),
            ).normalized()
    except Exception:
        return UserPreferences()


def save_user_preferences(prefs: UserPreferences, db_path: str | Path | None = None) -> UserPreferences:
    """Persist validated user preferences into `user_preferences`."""
    clean = prefs.normalized()
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO user_preferences (
                id, preferred_topics_json, min_importance_score, digest_max_events, digest_enabled, updated_at
            ) VALUES (1, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
                preferred_topics_json = excluded.preferred_topics_json,
                min_importance_score = excluded.min_importance_score,
                digest_max_events = excluded.digest_max_events,
                digest_enabled = excluded.digest_enabled,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                json.dumps(clean.preferred_topics),
                clean.min_importance_score,
                clean.digest_max_events,
                1 if clean.digest_enabled else 0,
            ),
        )
    return clean


def compute_topic_boost(event_topics: Iterable[str], preferred_topics: Iterable[str]) -> float:
    """Bounded personalization boost in [0.0, 0.15] when event topics match user interests."""
    pref = {str(p).strip().lower() for p in preferred_topics if str(p).strip()}
    if not pref:
        return 0.0
    ev_text = " ".join(str(t).strip().lower() for t in event_topics if t)
    matches = sum(1 for p in pref if p in ev_text)
    return round(min(0.15, matches * 0.075), 4)
