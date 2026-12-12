"""
Shared pipeline processing engine for Keeping Up With AI V2.

Both `ContinuousMonitor` (daemon) and `orchestration.run_full_pipeline` (batch CLI)
delegate core processing stages to this module so ingestion, queueing, arXiv gating,
enrichment, analysis, delivery, and retention share identical semantics.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any, Optional

from keeping_up_with_ai.database.connection import db_session
from keeping_up_with_ai.database.retention import prune_articles
from keeping_up_with_ai.database.storage import save_article
from keeping_up_with_ai.delivery.telegram import TelegramConfig, send_notification_for_article
from keeping_up_with_ai.pipeline.jobs import enqueue_article
from keeping_up_with_ai.pipeline.state import STAGE_NEW, STAGE_STORED
from keeping_up_with_ai.processing.arxiv_selector import (
    is_arxiv_article,
    promote_top_arxiv_candidates,
)

logger = logging.getLogger(__name__)


def persist_normalized_articles(
    articles: list[dict[str, Any]],
    *,
    conn: Optional[sqlite3.Connection] = None,
    db_path: str | Path | None = None,
) -> int:
    """
    Persist normalized articles into `articles` and enqueue newly inserted rows
    into `article_pipeline_state` (`STORED` for arXiv, `NEW` otherwise).
    Returns count of newly inserted articles.
    """
    if not articles:
        return 0

    def _run(c: sqlite3.Connection) -> int:
        inserted = 0
        for article in articles:
            try:
                is_new = save_article(article, conn=c)
                if not is_new:
                    continue
                row = c.execute(
                    "SELECT id, source, link FROM articles WHERE link = ?",
                    (article["link"],),
                ).fetchone()
                if row:
                    aid = int(row["id"])
                    init_stage = (
                        STAGE_STORED
                        if is_arxiv_article(row["source"] or "", row["link"] or "")
                        else STAGE_NEW
                    )
                    enqueue_article(aid, stage=init_stage, conn=c)
                    logger.info("[ARTICLE %d] stored (stage: %s)", aid, init_stage)
                    inserted += 1
            except Exception as exc:
                logger.error("Storage error for '%s': %s", article.get("link"), exc)
        return inserted

    if conn is not None:
        return _run(conn)

    with db_session(db_path) as own_conn:
        return _run(own_conn)


def promote_arxiv(
    daily_budget: Optional[int] = None,
    *,
    conn: Optional[sqlite3.Connection] = None,
    db_path: str | Path | None = None,
) -> int:
    """Promote top-ranked `STORED` arXiv articles up to the daily UTC budget."""
    if conn is not None:
        return len(promote_top_arxiv_candidates(daily_budget=daily_budget, conn=conn))

    with db_session(db_path) as own_conn:
        return len(promote_top_arxiv_candidates(daily_budget=daily_budget, conn=own_conn))


def run_retention_maintenance(
    *,
    db_path: str | Path | None = None,
    days: Optional[int] = None,
) -> dict[str, Any]:
    """Execute rolling retention archival and FK-safe pruning."""
    return prune_articles(db_path=db_path, days=days)


def deliver_pending_notifications(
    *,
    config: Optional[TelegramConfig] = None,
    db_path: str | Path | None = None,
    mark_skipped_if_disabled: bool = True,
) -> dict[str, int]:
    """
    Deliver all `ANALYZED` articles with completed analysis via Telegram.
    Returns counts dict: `{sent, skipped, disabled, failed, uncertain}`.
    """
    cfg = config or TelegramConfig.from_env()
    counts = {"sent": 0, "skipped": 0, "disabled": 0, "failed": 0, "uncertain": 0}

    with db_session(db_path, readonly=True) as conn:
        rows = conn.execute(
            """
            SELECT a.id as article_id
            FROM articles a
            JOIN article_analysis an ON a.id = an.article_id
            JOIN article_pipeline_state p ON a.id = p.article_id
            WHERE p.stage IN ('ANALYZED', 'DELIVERY_FAILED') AND an.status = 'completed'
            ORDER BY a.id ASC
            """
        ).fetchall()
        article_ids = [int(r["article_id"]) for r in rows]

    for aid in article_ids:
        res = send_notification_for_article(
            article_id=aid,
            config=cfg,
            db_path=db_path,
            mark_skipped_if_disabled=mark_skipped_if_disabled,
        )
        st = res.get("status")
        if st in counts:
            counts[st] += 1

    return counts
