"""
Atomic SQLite-backed persistent quota reservation and reconciliation manager.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from keeping_up_with_ai.database.connection import db_session
from keeping_up_with_ai.llm.registry import QuotaPolicy


@dataclass(frozen=True)
class QuotaReservation:
    provider_id: str
    model_id: str
    minute_key: str
    day_key: str
    estimated_tokens: int
    shared_across_models: bool


def _day_key(now: datetime, reset_mode: str) -> str:
    if reset_mode == "pacific_day":
        # Approximate PT (UTC-8) conservatively for daily reset alignment
        pt = now - timedelta(hours=8)
        return pt.strftime("%Y-%m-%d")
    return now.strftime("%Y-%m-%d")


class QuotaManager:
    """Tracks RPM, RPD, TPM, and TPD conservatively in SQLite `provider_usage`."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = db_path

    def _model_key(self, model_id: str, policy: QuotaPolicy) -> str:
        return "__shared__" if policy.shared_across_models else model_id

    def has_capacity(
        self,
        provider_id: str,
        model_id: str,
        policy: QuotaPolicy,
        *,
        estimated_tokens: int = 800,
        now: Optional[datetime] = None,
    ) -> bool:
        if policy.rpm is None and policy.rpd is None and policy.tpm is None and policy.tpd is None:
            return True

        ts = now or datetime.now(timezone.utc)
        mkey = ts.strftime("%Y-%m-%dT%H:%M")
        dkey = _day_key(ts, policy.reset_mode)
        mk = self._model_key(model_id, policy)

        with db_session(self.db_path, readonly=True) as conn:
            if policy.rpm is not None or policy.tpm is not None:
                row = conn.execute(
                    """
                    SELECT reserved_requests, completed_requests, reserved_tokens, actual_tokens, exhausted
                    FROM provider_usage
                    WHERE provider_id = ? AND model_id = ? AND window_type = 'minute' AND window_key = ?
                    """,
                    (provider_id, mk, mkey),
                ).fetchone()
                if row:
                    if row["exhausted"]:
                        return False
                    reqs = int(row["reserved_requests"]) + int(row["completed_requests"])
                    toks = int(row["reserved_tokens"]) + int(row["actual_tokens"])
                    if policy.rpm is not None and reqs >= policy.rpm:
                        return False
                    if policy.tpm is not None and (toks + estimated_tokens) > policy.tpm:
                        return False

            if policy.rpd is not None or policy.tpd is not None:
                row = conn.execute(
                    """
                    SELECT reserved_requests, completed_requests, reserved_tokens, actual_tokens, exhausted
                    FROM provider_usage
                    WHERE provider_id = ? AND model_id = ? AND window_type = 'day' AND window_key = ?
                    """,
                    (provider_id, mk, dkey),
                ).fetchone()
                if row:
                    if row["exhausted"]:
                        return False
                    reqs = int(row["reserved_requests"]) + int(row["completed_requests"])
                    toks = int(row["reserved_tokens"]) + int(row["actual_tokens"])
                    if policy.rpd is not None and reqs >= policy.rpd:
                        return False
                    if policy.tpd is not None and (toks + estimated_tokens) > policy.tpd:
                        return False

        return True

    def reserve(
        self,
        provider_id: str,
        model_id: str,
        policy: QuotaPolicy,
        *,
        estimated_tokens: int = 800,
        now: Optional[datetime] = None,
    ) -> Optional[QuotaReservation]:
        ts = now or datetime.now(timezone.utc)
        mkey = ts.strftime("%Y-%m-%dT%H:%M")
        dkey = _day_key(ts, policy.reset_mode)
        mk = self._model_key(model_id, policy)

        if policy.rpm is None and policy.rpd is None and policy.tpm is None and policy.tpd is None:
            return QuotaReservation(provider_id, mk, mkey, dkey, estimated_tokens, policy.shared_across_models)

        with db_session(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            for wtype, wkey, rcap, tcap in (
                ("minute", mkey, policy.rpm, policy.tpm),
                ("day", dkey, policy.rpd, policy.tpd),
            ):
                if rcap is None and tcap is None:
                    continue
                row = conn.execute(
                    """
                    SELECT reserved_requests, completed_requests, reserved_tokens, actual_tokens, exhausted
                    FROM provider_usage
                    WHERE provider_id = ? AND model_id = ? AND window_type = ? AND window_key = ?
                    """,
                    (provider_id, mk, wtype, wkey),
                ).fetchone()
                if row:
                    if row["exhausted"]:
                        return None
                    reqs = int(row["reserved_requests"]) + int(row["completed_requests"])
                    toks = int(row["reserved_tokens"]) + int(row["actual_tokens"])
                    if rcap is not None and reqs >= rcap:
                        return None
                    if tcap is not None and (toks + estimated_tokens) > tcap:
                        return None

            for wtype, wkey, rcap, tcap in (
                ("minute", mkey, policy.rpm, policy.tpm),
                ("day", dkey, policy.rpd, policy.tpd),
            ):
                if rcap is None and tcap is None:
                    continue
                conn.execute(
                    """
                    INSERT INTO provider_usage (
                        provider_id, model_id, window_type, window_key,
                        reserved_requests, reserved_tokens, updated_at
                    ) VALUES (?, ?, ?, ?, 1, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(provider_id, model_id, window_type, window_key) DO UPDATE SET
                        reserved_requests = reserved_requests + 1,
                        reserved_tokens = reserved_tokens + excluded.reserved_tokens,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (provider_id, mk, wtype, wkey, estimated_tokens),
                )

        return QuotaReservation(provider_id, mk, mkey, dkey, estimated_tokens, policy.shared_across_models)

    def reconcile(
        self,
        reservation: Optional[QuotaReservation],
        *,
        actual_tokens: Optional[int],
        completed: bool,
    ) -> None:
        if reservation is None:
            return
        with db_session(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            for wtype, wkey in (("minute", reservation.minute_key), ("day", reservation.day_key)):
                if completed:
                    used = actual_tokens if actual_tokens is not None else reservation.estimated_tokens
                    unk = 1 if actual_tokens is None else 0
                    conn.execute(
                        """
                        UPDATE provider_usage
                        SET reserved_requests = MAX(0, reserved_requests - 1),
                            completed_requests = completed_requests + 1,
                            reserved_tokens = MAX(0, reserved_tokens - ?),
                            actual_tokens = actual_tokens + ?,
                            unknown_usage_count = unknown_usage_count + ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE provider_id = ? AND model_id = ? AND window_type = ? AND window_key = ?
                        """,
                        (
                            reservation.estimated_tokens,
                            int(used),
                            unk,
                            reservation.provider_id,
                            reservation.model_id,
                            wtype,
                            wkey,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE provider_usage
                        SET reserved_requests = MAX(0, reserved_requests - 1),
                            reserved_tokens = MAX(0, reserved_tokens - ?),
                            updated_at = CURRENT_TIMESTAMP
                        WHERE provider_id = ? AND model_id = ? AND window_type = ? AND window_key = ?
                        """,
                        (
                            reservation.estimated_tokens,
                            reservation.provider_id,
                            reservation.model_id,
                            wtype,
                            wkey,
                        ),
                    )

    def mark_daily_exhausted(
        self,
        provider_id: str,
        model_id: str,
        policy: QuotaPolicy,
        *,
        now: Optional[datetime] = None,
    ) -> None:
        ts = now or datetime.now(timezone.utc)
        dkey = _day_key(ts, policy.reset_mode)
        mk = self._model_key(model_id, policy)
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO provider_usage (
                    provider_id, model_id, window_type, window_key, exhausted, updated_at
                ) VALUES (?, ?, 'day', ?, 1, CURRENT_TIMESTAMP)
                ON CONFLICT(provider_id, model_id, window_type, window_key) DO UPDATE SET
                    exhausted = 1,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (provider_id, mk, dkey),
            )
