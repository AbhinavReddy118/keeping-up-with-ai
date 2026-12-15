"""
End-to-end pipeline orchestration.

Chains ingestion, deduplication, LLM analysis, deterministic ranking,
and Telegram delivery into a single command.
"""

import logging
import os
import re
from typing import Optional

from keeping_up_with_ai.config.settings import LLM_BATCH_SIZE, LLM_MAX_RETRIES
from keeping_up_with_ai.database.connection import db_session
from keeping_up_with_ai.delivery.telegram import TelegramConfig, deliver_ranked_articles
from keeping_up_with_ai.ingestion.pipeline import run_pipeline
from keeping_up_with_ai.pipeline.engine import (
    classify_pending_articles,
    cluster_unassigned_articles,
    promote_arxiv,
    resolve_telegram_delivery_mode,
    run_event_analysis_cycle,
    run_retention_maintenance,
)
from keeping_up_with_ai.pipeline.jobs import enqueue_article
from keeping_up_with_ai.pipeline.state import STAGE_NEW, STAGE_STORED
from keeping_up_with_ai.pipeline.worker import AnalysisWorker
from keeping_up_with_ai.ranking import (
    get_completed_articles_for_ranking,
    rank_articles,
)

logger = logging.getLogger(__name__)


_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]+")


def _load_topic_weights() -> dict[str, float]:
    """Read topic weights from TOPIC_WEIGHTS env var.

    Format: "agent:1.5,reasoning:1.3,tool:1.2".
    Empty / missing => empty dict (no personalization).
    """
    raw = os.environ.get("TOPIC_WEIGHTS", "").strip()
    if not raw:
        return {}
    out: dict[str, float] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair or ":" not in pair:
            continue
        key, val = pair.split(":", 1)
        key = key.strip().lower()
        try:
            w = float(val.strip())
        except ValueError:
            continue
        if key and w > 0:
            out[key] = w
    return out


def _tokenize(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text or "")}


def apply_personalization(
    ranked_articles: list[dict],
    topic_weights: Optional[dict[str, float]] = None,
    bonus_cap: float = 0.20,
) -> list[dict]:
    """Re-rank after a topic-weight nudge.

    Each article's final_score gets a bonus in [0, bonus_cap] based on whether
    any of its topic keywords appears in the title+summary. The deterministic
    ranking itself is unchanged; only the score used for delivery is shifted.

    Bonus is additive, capped, and never demotes an article below the original.
    """
    if not ranked_articles or not topic_weights:
        return ranked_articles

    # Pre-tokenize keywords once
    keyword_tokens: dict[str, set[str]] = {
        k: {t for t in _WORD_RE.findall(k.lower()) if t}
        for k in topic_weights
    }

    adjusted: list[dict] = []
    for art in ranked_articles:
        text = f"{art.get('title', '')} {art.get('summary', '')}"
        toks = _tokenize(text)
        bonus = 0.0
        for keyword, weight in topic_weights.items():
            kw_tokens = keyword_tokens.get(keyword) or set()
            if kw_tokens & toks:
                # weight=1.0 => no nudge; weight=1.5 => +50% of cap; etc.
                bonus += bonus_cap * max(0.0, (weight - 1.0))
        bonus = min(bonus, bonus_cap)

        original = float(art.get("final_score", 0.0) or 0.0)
        new_score = min(1.0, original + bonus)

        new_art = dict(art)
        new_art["final_score"] = round(new_score, 6)
        new_art["_personalization_bonus"] = round(bonus, 6)
        adjusted.append(new_art)

    def _sort_key(a: dict) -> tuple:
        # Mirror rank_articles' tie-breaking: score DESC, published_at DESC, id ASC
        pub = a.get("published_at")
        epoch = 0.0
        if pub:
            try:
                from keeping_up_with_ai.ranking.scorer import parse_datetime_safe

                dt = parse_datetime_safe(pub)
                if dt is not None:
                    epoch = dt.timestamp()
            except Exception:
                epoch = 0.0
        return (-round(float(a["final_score"]), 6), -epoch, a.get("article_id", 0))

    adjusted.sort(key=_sort_key)
    return adjusted


def run_full_pipeline(
    sources: Optional[list[dict]] = None,
    timeout: int = 10,
    deduplicate: bool = True,
    analyze: bool = True,
    analysis_limit: Optional[int] = None,
    max_retries: Optional[int] = None,
    provider=None,
    rank: bool = True,
    rank_limit: int = 10,
    deliver: bool = True,
    telegram_config: Optional[TelegramConfig] = None,
    db_path=None,
    topic_weights: Optional[dict[str, float]] = None,
    retention_days: Optional[int] = None,
) -> dict:
    """
    Execute the complete intelligence pipeline.

    Stages:
        0. Retention pruning (archive + delete articles older than RETENTION_DAYS)
        1. Ingestion (fetch, normalize, deduplicate, persist)
        2. LLM batch analysis of unanalyzed articles
        3. Deterministic ranking of completed analyses
        4. Optional topic-weight personalization re-rank
        5. Telegram delivery of top ranked stories

    Returns:
        dict with keys ``retention``, ``ingestion``, ``analysis``, ``ranking``, ``delivery``.
    """
    if topic_weights is None:
        topic_weights = _load_topic_weights()

    result = {
        "personalization": {
            "enabled": bool(topic_weights),
            "weights": dict(topic_weights),
        }
    }

    retention_report = run_retention_maintenance(db_path=db_path, days=retention_days)
    result["retention"] = retention_report
    if retention_report.get("enabled"):
        logger.info(
            "Retention: archived %d, deleted %d (cutoff %s)",
            retention_report["archived"],
            retention_report["deleted"],
            retention_report["cutoff"],
        )

    with _open_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COALESCE(MAX(id), 0) FROM articles")
        max_id_before = cursor.fetchone()[0]

    ingestion_summary = run_pipeline(
        sources=sources,
        timeout=timeout,
        deduplicate=deduplicate,
        db_path=db_path,
    )
    result["ingestion"] = ingestion_summary
    logger.info(
        "Ingestion complete: %d fetched, %d inserted, %d duplicates",
        ingestion_summary["total_fetched"],
        ingestion_summary["total_inserted"],
        ingestion_summary["total_duplicates"],
    )

    if analyze:
        # Initialize pipeline state for articles newly inserted during this run
        # Preserves historical unstaged articles (id <= max_id_before) strictly untouched.
        # arXiv articles are staged as 'STORED' (subject to selection gating); non-arXiv as 'NEW'.
        with _open_connection(db_path) as conn:
            from keeping_up_with_ai.processing.arxiv_selector import is_arxiv_article

            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, source, link FROM articles
                WHERE id > ?
                  AND id NOT IN (SELECT article_id FROM article_pipeline_state)
                """,
                (max_id_before,),
            )
            for row in cursor.fetchall():
                aid = row["id"]
                is_arxiv = is_arxiv_article(row["source"] or "", row["link"] or "")
                init_stage = STAGE_STORED if is_arxiv else STAGE_NEW
                enqueue_article(aid, stage=init_stage, conn=conn)
            conn.commit()

        # Promote eligible STORED arXiv articles within daily UTC budget
        promote_arxiv(db_path=db_path)

        if os.getenv("EVENT_CLUSTERING_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}:
            result["clustering"] = cluster_unassigned_articles(db_path=db_path, limit=analysis_limit or LLM_BATCH_SIZE)
        if os.getenv("EVENT_ANALYSIS_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}:
            result["event_analysis"] = run_event_analysis_cycle(
                db_path=db_path,
                limit=int(os.getenv("EVENT_ANALYSIS_BATCH_SIZE", "5")),
                provider=provider,
            )
        if os.getenv("RELEVANCE_CLASSIFICATION_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}:
            result["relevance"] = classify_pending_articles(db_path=db_path, limit=analysis_limit or LLM_BATCH_SIZE)

        try:
            effective_limit = analysis_limit if analysis_limit is not None else LLM_BATCH_SIZE
            effective_retries = max_retries if max_retries is not None else LLM_MAX_RETRIES
            worker = AnalysisWorker(
                db_path=db_path,
                provider=provider,
                max_retries=effective_retries,
                enrich=True,
            )
            stats = worker.run_batch(limit=effective_limit)
            result["analysis"] = {
                "total_attempted": stats["attempted"],
                "completed": stats["completed"],
                "failed": stats["failed"],
                "retries_attempted": 0,
            }
            logger.info(
                "Analysis complete: %d attempted, %d completed, %d failed",
                stats["attempted"],
                stats["completed"],
                stats["failed"],
            )
        except Exception as exc:
            from keeping_up_with_ai.llm.exceptions import LLMConfigurationError

            if isinstance(exc, LLMConfigurationError):
                logger.error("LLM configuration invalid: %s", exc)
                result["analysis"] = {
                    "error": str(exc),
                    "total_attempted": 0,
                    "completed": 0,
                    "failed": 0,
                    "retries_attempted": 0,
                }
            else:
                raise

    ranked_articles = []
    if rank:
        with _open_connection(db_path) as conn:
            completed = get_completed_articles_for_ranking(conn=conn)
        ranked = rank_articles(completed, limit=rank_limit)
        ranked_articles = [
            {
                "article_id": item.article_id,
                "title": item.title,
                "source": item.source,
                "link": item.link,
                "published_at": item.published_at,
                "final_score": item.final_score,
                "event_type": item.event_type,
                "summary": item.summary,
            }
            for item in ranked
        ]
        if topic_weights:
            ranked_articles = apply_personalization(ranked_articles, topic_weights)
        result["ranking"] = {
            "count": len(ranked_articles),
            "articles": ranked_articles,
        }
        logger.info("Ranking complete: %d articles ranked", len(ranked_articles))

    if deliver:
        config = telegram_config or TelegramConfig.from_env()
        mode = resolve_telegram_delivery_mode(config)
        if mode == "event_digest":
            from keeping_up_with_ai.delivery.telegram import deliver_event_digest

            result["delivery"] = deliver_event_digest(config=config, db_path=db_path)
        elif ranked_articles:
            delivery_report = deliver_ranked_articles(
                ranked_articles,
                config,
                db_path=db_path,
                deduplicate=True,
            )
            result["delivery"] = delivery_report
        else:
            result["delivery"] = {"enabled": False, "skipped": True}
    else:
        result["delivery"] = {"enabled": False, "skipped": True}

    return result


def _open_connection(db_path):
    """Helper to open a SQLite connection, importing lazily to avoid cycles."""
    from keeping_up_with_ai.database.connection import get_connection

    return get_connection(db_path)
