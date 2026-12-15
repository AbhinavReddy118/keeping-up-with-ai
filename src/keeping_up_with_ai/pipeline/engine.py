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
from keeping_up_with_ai.database.storage import record_duplicate_relation, save_article
from keeping_up_with_ai.delivery.telegram import TelegramConfig, send_notification_for_article
from keeping_up_with_ai.pipeline.jobs import enqueue_article
from keeping_up_with_ai.pipeline.state import STAGE_NEW, STAGE_STORED
from keeping_up_with_ai.processing.arxiv_selector import (
    is_arxiv_article,
    promote_top_arxiv_candidates,
)
from keeping_up_with_ai.processing.deduplication import (
    find_existing_exact_duplicate,
    find_near_duplicate,
)
from keeping_up_with_ai.processing.quality_filter import evaluate_article_quality

logger = logging.getLogger(__name__)


def persist_normalized_articles(
    articles: list[dict[str, Any]],
    *,
    conn: Optional[sqlite3.Connection] = None,
    db_path: str | Path | None = None,
    near_dup_auto_suppress: bool = False,
) -> int:
    """
    Persist normalized articles into `articles` with persistent cross-run exact
    deduplication, candidate-blocked near-duplicate evaluation, and preliminary
    quality filtering. Enqueues eligible articles into `article_pipeline_state`.
    Returns count of newly inserted articles.
    """
    if not articles:
        return 0

    def _run(c: sqlite3.Connection) -> int:
        inserted = 0
        for article in articles:
            try:
                q = evaluate_article_quality(article)
                art_payload = dict(article)
                art_payload["quality_status"] = q["quality_status"]
                art_payload["quality_reason"] = q["quality_reason"]

                # 1. Persistent exact duplicate check (across batches, sources, restarts)
                exact_dup = find_existing_exact_duplicate(
                    c,
                    link=art_payload["link"],
                    canonical_url=art_payload.get("canonical_url"),
                    source=art_payload.get("source"),
                    source_entry_id=art_payload.get("source_entry_id"),
                    content_fp=art_payload.get("content_fingerprint"),
                )
                if exact_dup is not None:
                    target_id = exact_dup["duplicate_of_article_id"]
                    if exact_dup.get("is_updated_content"):
                        c.execute(
                            """
                            UPDATE articles
                            SET summary = COALESCE(?, summary),
                                content_fingerprint = ?,
                                title_fingerprint = COALESCE(?, title_fingerprint),
                                raw_content = ?
                            WHERE id = ?
                            """,
                            (
                                art_payload.get("summary"),
                                art_payload.get("content_fingerprint"),
                                art_payload.get("title_fingerprint"),
                                art_payload.get("raw_content", "{}"),
                                target_id,
                            ),
                        )
                        logger.info("[ARTICLE %d] updated content detected via %s", target_id, exact_dup["match_type"])
                        from keeping_up_with_ai.events.jobs import invalidate_events_for_article

                        invalidate_events_for_article(target_id, conn=c)
                    else:
                        record_duplicate_relation(
                            duplicate_of_article_id=target_id,
                            match_type=exact_dup["match_type"],
                            similarity_score=1.0,
                            source=art_payload.get("source"),
                            candidate_link=art_payload.get("link"),
                            candidate_title=art_payload.get("title"),
                            suppressed=True,
                            conn=c,
                        )
                    continue

                # 2. Candidate-blocked near-duplicate check (shadow mode by default)
                near_dup = find_near_duplicate(
                    c,
                    title=art_payload["title"],
                    summary=art_payload.get("summary"),
                    source=art_payload.get("source"),
                    auto_suppress=near_dup_auto_suppress,
                )
                if near_dup and near_dup.get("suppressed"):
                    record_duplicate_relation(
                        duplicate_of_article_id=near_dup["duplicate_of_article_id"],
                        match_type=near_dup["match_type"],
                        similarity_score=near_dup["similarity_score"],
                        source=art_payload.get("source"),
                        candidate_link=art_payload.get("link"),
                        candidate_title=art_payload.get("title"),
                        suppressed=True,
                        conn=c,
                    )
                    continue

                is_new = save_article(art_payload, conn=c)
                if not is_new:
                    continue
                row = c.execute(
                    "SELECT id, source, link FROM articles WHERE link = ?",
                    (art_payload["link"],),
                ).fetchone()
                if row:
                    aid = int(row["id"])
                    if near_dup is not None:
                        record_duplicate_relation(
                            article_id=aid,
                            duplicate_of_article_id=near_dup["duplicate_of_article_id"],
                            match_type=near_dup["match_type"],
                            similarity_score=near_dup["similarity_score"],
                            source=art_payload.get("source"),
                            candidate_link=art_payload.get("link"),
                            candidate_title=art_payload.get("title"),
                            suppressed=False,
                            conn=c,
                        )
                    if q["quality_status"] != "quarantined":
                        init_stage = (
                            STAGE_STORED
                            if is_arxiv_article(row["source"] or "", row["link"] or "")
                            else STAGE_NEW
                        )
                        enqueue_article(aid, stage=init_stage, conn=c)
                        logger.info("[ARTICLE %d] stored (stage: %s)", aid, init_stage)
                    else:
                        logger.info("[ARTICLE %d] quarantined (%s)", aid, q["quality_reason"])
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


def cluster_unassigned_articles(
    *,
    db_path: str | Path | None = None,
    limit: int = 50,
    clusterer: Any = None,
) -> dict[str, int]:
    """
    Bounded replay/clustering pass for accepted articles not yet in `event_articles`.
    Gracefully isolates embedding/clustering failures per article so no article is lost.
    """
    from keeping_up_with_ai.events.clustering import IncrementalEventClusterer

    active_clusterer = clusterer or IncrementalEventClusterer(db_path=db_path)
    stats = {"processed": 0, "new_events": 0, "joined_events": 0, "failed": 0}

    with db_session(db_path, readonly=True) as ro_conn:
        rows = ro_conn.execute(
            """
            SELECT a.*
            FROM articles a
            LEFT JOIN event_articles ea ON a.id = ea.article_id
            WHERE ea.article_id IS NULL
              AND COALESCE(a.quality_status, 'accepted') != 'quarantined'
            ORDER BY a.id ASC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        ).fetchall()
        candidates = [dict(r) for r in rows]

    for art in candidates:
        try:
            res = active_clusterer.assign_article(art)
            stats["processed"] += 1
            if res.get("created_new"):
                stats["new_events"] += 1
            else:
                stats["joined_events"] += 1
        except Exception as exc:
            stats["failed"] += 1
            logger.warning("[ARTICLE %s] Event clustering failed: %s", art.get("id"), exc)

    return stats


def classify_pending_articles(
    *,
    db_path: str | Path | None = None,
    limit: int = 50,
    service: Any = None,
) -> dict[str, int]:
    """
    Evaluate relevance, importance, and selective inference decisions for accepted
    articles not yet recorded in `inference_decisions`.
    """
    from keeping_up_with_ai.relevance.service import RelevanceService

    active_service = service or RelevanceService(db_path=db_path)
    stats = {
        "processed": 0,
        "high_priority": 0,
        "standard": 0,
        "uncertain": 0,
        "deferred": 0,
        "skipped": 0,
        "failed": 0,
    }

    with db_session(db_path, readonly=True) as ro_conn:
        rows = ro_conn.execute(
            """
            SELECT a.*, COALESCE(e.source_count, 1) as event_source_count
            FROM articles a
            LEFT JOIN inference_decisions idc ON a.id = idc.article_id
            LEFT JOIN event_articles ea ON a.id = ea.article_id
            LEFT JOIN events e ON ea.event_id = e.id
            WHERE idc.article_id IS NULL
              AND COALESCE(a.quality_status, 'accepted') != 'quarantined'
            ORDER BY a.id ASC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        ).fetchall()
        candidates = [dict(r) for r in rows]

    for art in candidates:
        try:
            src_count = int(art.pop("event_source_count", 1) or 1)
            res = active_service.evaluate_article(art, event_source_count=src_count)
            stats["processed"] += 1
            prop = res["decision"].proposed_decision
            if prop == "ANALYZE_HIGH_PRIORITY":
                stats["high_priority"] += 1
            elif prop == "ANALYZE_STANDARD":
                stats["standard"] += 1
            elif prop == "REVIEW_UNCERTAIN":
                stats["uncertain"] += 1
            elif prop == "DEFER_LOW_PRIORITY":
                stats["deferred"] += 1
            elif prop == "SKIP_ANALYSIS_LOW_RELEVANCE":
                stats["skipped"] += 1
        except Exception as exc:
            stats["failed"] += 1
            logger.warning("[ARTICLE %s] Relevance classification failed: %s", art.get("id"), exc)

    return stats


def run_event_analysis_cycle(
    *,
    db_path: str | Path | None = None,
    limit: int = 5,
    max_retries: int = 2,
    provider: Any = None,
) -> dict[str, int]:
    """Bounded, persistent event-analysis cycle shared by monitor and batch CLI."""
    from keeping_up_with_ai.events.analysis import analyze_pending_events

    return analyze_pending_events(
        provider=provider,
        db_path=db_path,
        limit=limit,
        max_retries=max_retries,
    )


def resolve_telegram_delivery_mode(config: Optional[TelegramConfig] = None) -> str:
    """
    Resolve active delivery mode (`disabled`, `article`, or `event_digest`).
    Never allows both article and event digest modes to run simultaneously.
    """
    import os

    cfg = config or TelegramConfig.from_env()
    if not cfg.enabled:
        return "disabled"
    raw = os.getenv("TELEGRAM_DELIVERY_MODE", "").strip().lower()
    if raw in {"disabled", "article", "event_digest"}:
        return raw
    return "article"


def deliver_configured_notifications(
    *,
    config: Optional[TelegramConfig] = None,
    db_path: str | Path | None = None,
    mode: Optional[str] = None,
) -> dict[str, Any]:
    """Dispatch exclusively to event_digest or article delivery based on configuration."""
    from keeping_up_with_ai.delivery.telegram import deliver_event_digest

    cfg = config or TelegramConfig.from_env()
    active_mode = mode or resolve_telegram_delivery_mode(cfg)
    if active_mode == "event_digest":
        res = deliver_event_digest(config=cfg, db_path=db_path)
        return {"mode": "event_digest", "sent": int(res.get("count", 0)) if res.get("delivered") else 0, "detail": res}
    if active_mode == "article":
        counts = deliver_pending_notifications(config=cfg, db_path=db_path, mark_skipped_if_disabled=True)
        return {"mode": "article", "sent": counts["sent"], "detail": counts}
    counts = deliver_pending_notifications(config=cfg, db_path=db_path, mark_skipped_if_disabled=True)
    return {"mode": "disabled", "sent": 0, "detail": counts}
