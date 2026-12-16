"""
Explicit pipeline stage definitions, valid state transitions, and error classification.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import FrozenSet

from keeping_up_with_ai.llm.exceptions import (
    LLMConfigurationError,
    LLMMalformedResponseError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMSchemaValidationError,
    LLMTimeoutError,
)

logger = logging.getLogger(__name__)

# --- Ingestion & Analysis Stages ---
STAGE_STORED = "STORED"
STAGE_NEW = "NEW"
STAGE_ENRICHED = "ENRICHED"
STAGE_ANALYSIS_PENDING = "ANALYSIS_PENDING"
STAGE_ANALYZING = "ANALYZING"
STAGE_RETRY_WAIT = "RETRY_WAIT"
STAGE_WAITING_PROVIDER = "WAITING_PROVIDER"
STAGE_INSUFFICIENT_CONTENT = "INSUFFICIENT_CONTENT"
STAGE_ANALYZED = "ANALYZED"
STAGE_FAILED = "FAILED"

# --- Delivery Stages (distinguishing sent vs skipped/disabled/failed/uncertain) ---
STAGE_NOTIFIED = "NOTIFIED"  # Confirmed accepted by Telegram API (ok=True)
STAGE_DELIVERY_DISABLED = "DELIVERY_DISABLED"
STAGE_DELIVERY_SKIPPED = "DELIVERY_SKIPPED"
STAGE_DELIVERY_FAILED = "DELIVERY_FAILED"
STAGE_DELIVERY_UNCERTAIN = "DELIVERY_UNCERTAIN"

ACTIVE_QUEUE_STAGES: tuple[str, ...] = (
    STAGE_NEW,
    STAGE_ENRICHED,
    STAGE_ANALYSIS_PENDING,
    STAGE_RETRY_WAIT,
    STAGE_WAITING_PROVIDER,
)

PENDING_DASHBOARD_STAGES: tuple[str, ...] = (
    STAGE_NEW,
    STAGE_ENRICHED,
    STAGE_ANALYSIS_PENDING,
    STAGE_ANALYZING,
    STAGE_RETRY_WAIT,
    STAGE_WAITING_PROVIDER,
)

TERMINAL_ANALYSIS_STAGES: FrozenSet[str] = frozenset({
    STAGE_ANALYZED,
    STAGE_FAILED,
    STAGE_NOTIFIED,
    STAGE_DELIVERY_DISABLED,
    STAGE_DELIVERY_SKIPPED,
    STAGE_DELIVERY_FAILED,
    STAGE_DELIVERY_UNCERTAIN,
})

VALID_TRANSITIONS: dict[str, set[str]] = {
    STAGE_STORED: {STAGE_NEW},
    STAGE_NEW: {STAGE_ENRICHED, STAGE_ANALYZING, STAGE_FAILED},
    STAGE_ENRICHED: {STAGE_ANALYSIS_PENDING, STAGE_ANALYZING, STAGE_ANALYZED, STAGE_RETRY_WAIT, STAGE_FAILED},
    STAGE_ANALYSIS_PENDING: {STAGE_ANALYZING, STAGE_ANALYZED, STAGE_RETRY_WAIT, STAGE_FAILED},
    STAGE_RETRY_WAIT: {STAGE_ANALYZING, STAGE_ANALYSIS_PENDING, STAGE_WAITING_PROVIDER, STAGE_FAILED},
    STAGE_WAITING_PROVIDER: {STAGE_ANALYZING, STAGE_ANALYSIS_PENDING, STAGE_FAILED},
    STAGE_ANALYZING: {STAGE_ANALYZED, STAGE_RETRY_WAIT, STAGE_WAITING_PROVIDER, STAGE_INSUFFICIENT_CONTENT, STAGE_ANALYSIS_PENDING, STAGE_FAILED},
    STAGE_INSUFFICIENT_CONTENT: {STAGE_ENRICHED, STAGE_ANALYSIS_PENDING, STAGE_NEW, STAGE_FAILED},
    STAGE_ANALYZED: {
        STAGE_NOTIFIED,
        STAGE_DELIVERY_DISABLED,
        STAGE_DELIVERY_SKIPPED,
        STAGE_DELIVERY_FAILED,
        STAGE_DELIVERY_UNCERTAIN,
    },
    STAGE_DELIVERY_FAILED: {
        STAGE_NOTIFIED,
        STAGE_DELIVERY_DISABLED,
        STAGE_DELIVERY_SKIPPED,
        STAGE_DELIVERY_UNCERTAIN,
    },
    STAGE_FAILED: set(),
    STAGE_NOTIFIED: set(),
    STAGE_DELIVERY_DISABLED: set(),
    STAGE_DELIVERY_SKIPPED: set(),
    STAGE_DELIVERY_UNCERTAIN: set(),
}

TRANSIENT_LLM_ERRORS = (
    LLMTimeoutError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
)

PERMANENT_LLM_ERRORS = (
    LLMMalformedResponseError,
    LLMSchemaValidationError,
    LLMConfigurationError,
    ValueError,
)


def is_transient_error(exc: Exception) -> bool:
    """Return True if the exception represents a transient failure eligible for retry."""
    return isinstance(exc, TRANSIENT_LLM_ERRORS)


def is_infrastructure_outage_error(exc: Exception) -> bool:
    """Return True if the failure is a provider/network outage rather than content/schema quality."""
    return isinstance(exc, (LLMProviderUnavailableError, LLMTimeoutError, LLMRateLimitError))


def compute_retry_delay_seconds(attempt: int, base_seconds: int = 30, max_seconds: int = 3600) -> int:
    """Compute bounded exponential backoff delay in seconds."""
    exp = max(0, int(attempt) - 1)
    return min(int(base_seconds * (2 ** min(exp, 7))), max_seconds)


def is_valid_transition(current_stage: str, target_stage: str) -> bool:
    """Return True if transitioning from `current_stage` to `target_stage` is allowed."""
    if current_stage == target_stage:
        return True
    allowed = VALID_TRANSITIONS.get(current_stage)
    if allowed is None:
        return False
    return target_stage in allowed


def transition_stage(
    conn: sqlite3.Connection,
    article_id: int,
    target_stage: str,
    *,
    last_error: str | None = None,
    error_type: str | None = None,
) -> bool:
    """Safely transition an article's pipeline stage if valid."""
    row = conn.execute(
        "SELECT stage FROM article_pipeline_state WHERE article_id = ?",
        (article_id,),
    ).fetchone()
    if not row:
        return False

    current = row["stage"]
    if not is_valid_transition(current, target_stage):
        logger.warning(
            "[ARTICLE %d] Invalid state transition attempted: %s -> %s",
            article_id,
            current,
            target_stage,
        )
        return False

    conn.execute(
        """
        UPDATE article_pipeline_state
        SET stage = ?,
            last_error = ?,
            error_type = ?,
            updated_at = CURRENT_TIMESTAMP
        WHERE article_id = ?
        """,
        (target_stage, last_error, error_type, article_id),
    )
    return True
