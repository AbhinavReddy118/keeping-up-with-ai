"""
Lightweight SQLite-backed circuit breaker (`CLOSED`, `OPEN`, `HALF_OPEN`) per LLM provider.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from keeping_up_with_ai.database.connection import db_session

STATE_CLOSED = "CLOSED"
STATE_OPEN = "OPEN"
STATE_HALF_OPEN = "HALF_OPEN"


class CircuitBreakerManager:
    """Tracks passive provider health and prevents retry storms during outages."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: int = 120,
    ):
        self.db_path = db_path
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(5, int(cooldown_seconds))

    def can_attempt(self, provider_id: str, *, now: Optional[datetime] = None) -> tuple[bool, str]:
        ts = now or datetime.now(timezone.utc)
        with db_session(self.db_path, readonly=True) as conn:
            row = conn.execute(
                "SELECT circuit_state, cooldown_until FROM provider_health WHERE provider_id = ?",
                (provider_id,),
            ).fetchone()
            if not row:
                return True, STATE_CLOSED
            state = str(row["circuit_state"] or STATE_CLOSED)
            if state == STATE_OPEN:
                cd_raw = row["cooldown_until"]
                if cd_raw:
                    try:
                        cd_dt = datetime.fromisoformat(cd_raw.replace("Z", "+00:00"))
                        if ts >= cd_dt:
                            return True, STATE_HALF_OPEN
                    except ValueError:
                        return True, STATE_HALF_OPEN
                return False, STATE_OPEN
            return True, state

    def record_success(self, provider_id: str, *, latency_ms: Optional[float] = None, now: Optional[datetime] = None) -> None:
        ts_str = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT avg_latency_ms FROM provider_health WHERE provider_id = ?",
                (provider_id,),
            ).fetchone()
            new_avg = latency_ms
            if row and row["avg_latency_ms"] is not None and latency_ms is not None:
                new_avg = round((0.7 * float(row["avg_latency_ms"])) + (0.3 * float(latency_ms)), 2)

            conn.execute(
                """
                INSERT INTO provider_health (
                    provider_id, circuit_state, consecutive_failures, cooldown_until,
                    last_success_at, avg_latency_ms, updated_at
                ) VALUES (?, 'CLOSED', 0, NULL, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(provider_id) DO UPDATE SET
                    circuit_state = 'CLOSED',
                    consecutive_failures = 0,
                    cooldown_until = NULL,
                    last_success_at = excluded.last_success_at,
                    avg_latency_ms = COALESCE(excluded.avg_latency_ms, provider_health.avg_latency_ms),
                    updated_at = CURRENT_TIMESTAMP
                """,
                (provider_id, ts_str, new_avg),
            )

    def record_failure(
        self,
        provider_id: str,
        *,
        error_type: str,
        error_message: str,
        is_quota_exhaustion: bool = False,
        now: Optional[datetime] = None,
    ) -> str:
        ts = now or datetime.now(timezone.utc)
        if is_quota_exhaustion:
            # Daily quota exhaustion is NOT a permanent outage; keep circuit state unchanged
            with db_session(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO provider_health (
                        provider_id, circuit_state, last_error_type, last_error_message, updated_at
                    ) VALUES (?, 'CLOSED', ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(provider_id) DO UPDATE SET
                        last_error_type = excluded.last_error_type,
                        last_error_message = excluded.last_error_message,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (provider_id, error_type, error_message[:300]),
                )
            return STATE_CLOSED

        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT consecutive_failures FROM provider_health WHERE provider_id = ?",
                (provider_id,),
            ).fetchone()
            fails = (int(row["consecutive_failures"]) if row else 0) + 1
            new_state = STATE_OPEN if fails >= self.failure_threshold else STATE_CLOSED
            cooldown_until = (
                (ts + timedelta(seconds=self.cooldown_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")
                if new_state == STATE_OPEN
                else None
            )
            conn.execute(
                """
                INSERT INTO provider_health (
                    provider_id, circuit_state, consecutive_failures, cooldown_until,
                    last_error_type, last_error_message, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(provider_id) DO UPDATE SET
                    circuit_state = excluded.circuit_state,
                    consecutive_failures = excluded.consecutive_failures,
                    cooldown_until = excluded.cooldown_until,
                    last_error_type = excluded.last_error_type,
                    last_error_message = excluded.last_error_message,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (provider_id, new_state, fails, cooldown_until, error_type, error_message[:300]),
            )
            return new_state
