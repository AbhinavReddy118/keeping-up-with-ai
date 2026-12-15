"""
Continuous Intelligence Monitor (Step 2 - 13).

Single long-running unattended process:
SOURCE -> POLL -> INGEST -> NORMALIZE -> DEDUPLICATE -> STORE ->
ENRICH -> OPTIONAL LAYA SHADOW TRIAGE -> QWEN ANALYSIS -> RANK ->
WEB UI -> TELEGRAM -> REPEAT

Guarantees:
- Restart-safe and idempotent
- Bounded batch analysis (no historical backfill)
- Isolated failures (source, enrichment, LLM, or Telegram errors never crash the monitor)
- Observable structured logging with periodic heartbeats
- Clean signal handling (SIGINT, SIGTERM)
"""

import argparse
import json
import logging
import os
import random
import signal
import sys
import threading
import time
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Tuple

from keeping_up_with_ai.config import (
    ARXIV_DAILY_ANALYSIS_BUDGET,
    DATABASE_PATH,
    LLM_BATCH_SIZE,
    LLM_MAX_RETRIES,
    MONITOR_BATCH_SIZE,
    MONITOR_HEARTBEAT_SECONDS,
    MONITOR_POLL_INTERVAL_TIER1_MINUTES,
    MONITOR_POLL_INTERVAL_TIER2_MINUTES,
    MONITOR_POLL_INTERVAL_TIER3_HOURS,
    TELEGRAM_MIN_SCORE,
)
from keeping_up_with_ai.processing.arxiv_selector import (
    is_arxiv_article,
    promote_top_arxiv_candidates,
    reclassify_unprocessed_arxiv_articles,
)
from keeping_up_with_ai.database.connection import get_connection, init_db
from keeping_up_with_ai.processing.deduplication import deduplicate_articles
from keeping_up_with_ai.delivery.telegram import (
    TelegramConfig,
    format_telegram_update,
    is_article_delivered,
    record_article_delivery,
    send_notification_for_article,
    send_telegram_message,
    TelegramDeliveryError,
)
from keeping_up_with_ai.ingestion.enricher import enrich_article
from keeping_up_with_ai.ingestion.normalizer import normalize_article
from keeping_up_with_ai.ingestion.rss_reader import (
    FeedPermanentError,
    FeedRateLimitError,
    fetch_rss_feed_conditional,
)
from keeping_up_with_ai.llm.batch import BatchProcessor
from keeping_up_with_ai.pipeline.engine import (
    classify_pending_articles,
    cluster_unassigned_articles,
    deliver_configured_notifications,
    deliver_pending_notifications,
    persist_normalized_articles,
    promote_arxiv,
    resolve_telegram_delivery_mode,
    run_event_analysis_cycle,
    run_retention_maintenance,
)
from keeping_up_with_ai.pipeline.jobs import get_queue_stats
from keeping_up_with_ai.pipeline.state import PENDING_DASHBOARD_STAGES
from keeping_up_with_ai.pipeline.worker import AnalysisWorker
from keeping_up_with_ai.ranking.scorer import score_article
from keeping_up_with_ai.config.sources import DEFAULT_SOURCES, get_sources
from keeping_up_with_ai.database.storage import save_article

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("monitor")

# Backwards-compatible mapping derived from source registry
SOURCE_TIERS = {
    src["name"]: (src.get("trust_tier", "tier2"), src.get("poll_interval_seconds", 1800))
    for src in get_sources(enabled_only=True)
}


class ContinuousMonitor:
    """Orchestrates unattended continuous monitoring, ingestion, analysis, and notification."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        batch_size: int = MONITOR_BATCH_SIZE,
        max_retries: int = LLM_MAX_RETRIES,
        heartbeat_interval: int = MONITOR_HEARTBEAT_SECONDS,
        provider: Any = None,
        arxiv_daily_budget: int = ARXIV_DAILY_ANALYSIS_BUDGET,
    ):
        self.db_path = db_path or str(DATABASE_PATH)
        self.batch_size = max(1, batch_size)
        self.max_retries = max(1, max_retries)
        self.heartbeat_interval = max(5, heartbeat_interval)
        self.provider = provider
        self.arxiv_daily_budget = max(0, arxiv_daily_budget)
        self.running = False
        self.stop_event = threading.Event()
        self._last_heartbeat_time = 0.0
        self._last_retention_time = time.time()
        self.last_analysis_stats = {"attempted": 0, "completed": 0, "failed": 0}

        init_db(self.db_path)
        self.init_source_states()
        with self._open_conn() as conn:
            reclassify_unprocessed_arxiv_articles(conn=conn)
        self.analysis_worker = AnalysisWorker(
            db_path=self.db_path,
            provider=self.provider,
            max_retries=self.max_retries,
            enrich=True,
        )
        self.batch_processor = self.analysis_worker.batch_processor

    def _open_conn(self):
        conn = get_connection(self.db_path)
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    def init_source_states(self) -> None:
        """Seed source_state table with validated configured sources."""
        with self._open_conn() as conn:
            cursor = conn.cursor()
            for src in get_sources(enabled_only=True):
                name = src["name"]
                url = src["url"]
                tier = src.get("trust_tier", "tier2")
                interval = int(src.get("poll_interval_seconds", 1800))
                source_id = src.get("source_id")
                category = src.get("category", "other")
                priority = int(src.get("priority", 50))
                extraction_strategy = src.get("extraction_strategy", "rss_or_scrape")
                timeout_seconds = float(src.get("timeout_seconds", 15.0))
                cursor.execute(
                    """
                    INSERT INTO source_state (
                        source_name, url, tier, poll_interval_seconds, next_due_at,
                        source_id, category, priority, extraction_strategy, timeout_seconds
                    ) VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP, ?, ?, ?, ?, ?)
                    ON CONFLICT(source_name) DO UPDATE SET
                        url = excluded.url,
                        tier = excluded.tier,
                        poll_interval_seconds = excluded.poll_interval_seconds,
                        source_id = excluded.source_id,
                        category = excluded.category,
                        priority = excluded.priority,
                        extraction_strategy = excluded.extraction_strategy,
                        timeout_seconds = excluded.timeout_seconds
                    """,
                    (
                        name,
                        url,
                        tier,
                        interval,
                        source_id,
                        category,
                        priority,
                        extraction_strategy,
                        timeout_seconds,
                    ),
                )
            conn.commit()

    def get_due_sources(self, force_all: bool = False) -> List[Dict[str, Any]]:
        """Return sources that are currently due for polling."""
        with self._open_conn() as conn:
            cursor = conn.cursor()
            if force_all:
                cursor.execute("SELECT * FROM source_state ORDER BY source_name ASC")
            else:
                cursor.execute(
                    """
                    SELECT * FROM source_state 
                    WHERE next_due_at <= CURRENT_TIMESTAMP 
                    ORDER BY next_due_at ASC
                    """
                )
            rows = cursor.fetchall()
            return [dict(r) for r in rows]

    def poll_single_source(self, source_record: Dict[str, Any]) -> int:
        """
        Poll a single source conditionally.
        Isolates errors so one source failure never crashes the monitor.
        Returns the count of newly inserted articles.
        """
        name = source_record["source_name"]
        url = source_record["url"]
        interval = source_record.get("poll_interval_seconds", 1800)
        etag = source_record.get("etag")
        last_modified = source_record.get("last_modified")
        failures = source_record.get("consecutive_failures", 0)

        logger.info("[%s] polling", name.upper())
        new_inserted = 0

        try:
            entries, new_etag, new_last_mod, not_modified = fetch_rss_feed_conditional(
                url, timeout=15, etag=etag, last_modified=last_modified
            )

            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            next_due_dt = datetime.now(timezone.utc) + timedelta(seconds=interval)
            next_due_iso = next_due_dt.strftime("%Y-%m-%d %H:%M:%S")

            if not_modified:
                logger.info("[%s] 0 new articles (feed unchanged / 304)", name.upper())
                with self._open_conn() as conn:
                    conn.execute(
                        """
                        UPDATE source_state SET
                            last_polled_at = ?,
                            last_success_at = ?,
                            consecutive_failures = 0,
                            next_due_at = ?,
                            last_error = NULL
                        WHERE source_name = ?
                        """,
                        (now_iso, now_iso, next_due_iso, name),
                    )
                    conn.commit()
                return 0

            # Normalize entries
            source_cfg = {"name": name, "url": url, "type": "rss"}
            normalized = []
            for entry in entries:
                try:
                    norm = normalize_article(entry, source_cfg)
                    normalized.append(norm)
                except Exception as norm_err:
                    logger.debug("[%s] normalization skipped entry: %s", name.upper(), norm_err)

            # Deduplicate against current batch
            if normalized:
                dedup_result = deduplicate_articles(normalized)
                surviving = dedup_result["articles"]
            else:
                surviving = []

            # Persist newly discovered articles into DB and pipeline queue via shared engine
            with self._open_conn() as conn:
                new_inserted = persist_normalized_articles(surviving, conn=conn)

                # Update source state on success
                conn.execute(
                    """
                    UPDATE source_state SET
                        last_polled_at = ?,
                        last_success_at = ?,
                        consecutive_failures = 0,
                        next_due_at = ?,
                        etag = ?,
                        last_modified = ?,
                        last_error = NULL
                    WHERE source_name = ?
                    """,
                    (now_iso, now_iso, next_due_iso, new_etag, new_last_mod, name),
                )
                conn.commit()

            logger.info("[%s] %d new articles", name.upper(), new_inserted)
            return new_inserted

        except FeedRateLimitError as rl_exc:
            failures += 1
            base_backoff = rl_exc.retry_after_seconds or min(interval * (2 ** min(failures, 4)), 86400)
            backoff_sec = min(int(base_backoff * random.uniform(1.0, 1.15)), 86400)
            next_due_dt = datetime.now(timezone.utc) + timedelta(seconds=backoff_sec)
            next_due_iso = next_due_dt.strftime("%Y-%m-%d %H:%M:%S")
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            logger.warning("[%s] rate limited (429): %s (retry in %ds)", name.upper(), rl_exc, backoff_sec)
            with self._open_conn() as conn:
                conn.execute(
                    """
                    UPDATE source_state SET
                        last_polled_at = ?,
                        consecutive_failures = ?,
                        next_due_at = ?,
                        last_http_status = 429,
                        last_error = ?
                    WHERE source_name = ?
                    """,
                    (now_iso, failures, next_due_iso, str(rl_exc), name),
                )
                conn.commit()
            return 0

        except FeedPermanentError as perm_exc:
            failures += 1
            backoff_sec = min(max(interval * 4, 21600), 86400)
            next_due_dt = datetime.now(timezone.utc) + timedelta(seconds=backoff_sec)
            next_due_iso = next_due_dt.strftime("%Y-%m-%d %H:%M:%S")
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            logger.error("[%s] permanent HTTP error: %s (retry in %ds)", name.upper(), perm_exc, backoff_sec)
            with self._open_conn() as conn:
                conn.execute(
                    """
                    UPDATE source_state SET
                        last_polled_at = ?,
                        consecutive_failures = ?,
                        next_due_at = ?,
                        last_error = ?
                    WHERE source_name = ?
                    """,
                    (now_iso, failures, next_due_iso, str(perm_exc), name),
                )
                conn.commit()
            return 0

        except Exception as exc:
            failures += 1
            # Bounded exponential backoff with +/-10% jitter, capped at 24 hours
            raw_backoff = min(interval * (2 ** min(failures, 4)), 86400)
            backoff_sec = max(1, int(raw_backoff * random.uniform(0.9, 1.1)))
            next_due_dt = datetime.now(timezone.utc) + timedelta(seconds=backoff_sec)
            next_due_iso = next_due_dt.strftime("%Y-%m-%d %H:%M:%S")
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

            logger.error("[%s] failed: %s (retry in %ds)", name.upper(), exc, backoff_sec)
            with self._open_conn() as conn:
                conn.execute(
                    """
                    UPDATE source_state SET
                        last_polled_at = ?,
                        consecutive_failures = ?,
                        next_due_at = ?,
                        last_error = ?
                    WHERE source_name = ?
                    """,
                    (now_iso, failures, next_due_iso, str(exc), name),
                )
                conn.commit()
            return 0

    def poll_due_sources(self, force_all: bool = False) -> int:
        """Poll all currently due sources and return total newly inserted articles."""
        due = self.get_due_sources(force_all=force_all)
        total_inserted = 0
        for src in due:
            if self.stop_event.is_set():
                break
            inserted = self.poll_single_source(src)
            total_inserted += inserted
        return total_inserted

    def select_and_promote_arxiv_articles(self) -> int:
        """
        Promote top-ranked stored arXiv articles up to the daily analysis budget.
        Returns count of newly promoted articles.
        """
        with self._open_conn() as conn:
            return promote_arxiv(daily_budget=self.arxiv_daily_budget, conn=conn)

    def process_pending_articles(self) -> int:
        """
        Process up to `self.batch_size` pending articles via the shared AnalysisWorker.
        Returns count of successfully analyzed articles.
        """
        stats = self.analysis_worker.run_batch(limit=self.batch_size)
        self.last_analysis_stats = stats
        return stats["completed"]

    def send_notifications(self) -> int:
        """
        Deliver notifications according to `TELEGRAM_DELIVERY_MODE` (`disabled`, `article`, or `event_digest`).
        Honors `EVENT_DIGEST_INTERVAL_MINUTES` in `event_digest` mode.
        """
        cfg = TelegramConfig.from_env()
        mode = resolve_telegram_delivery_mode(cfg)
        if mode == "event_digest":
            interval_sec = max(60, int(os.getenv("EVENT_DIGEST_INTERVAL_MINUTES", "60")) * 60)
            last_digest = getattr(self, "_last_digest_time", 0.0)
            now = time.time()
            if last_digest and (now - last_digest) < interval_sec:
                return 0
            res = deliver_configured_notifications(config=cfg, db_path=self.db_path, mode="event_digest")
            if res["sent"] > 0:
                self._last_digest_time = now
            return int(res["sent"])

        res = deliver_configured_notifications(config=cfg, db_path=self.db_path, mode=mode)
        return int(res["sent"])

    def send_notification_for_article(
        self,
        article_id: int,
        config: Optional[TelegramConfig] = None,
        mark_skipped_if_disabled: bool = False,
    ) -> Dict[str, Any]:
        """
        Targeted delivery path: deliver a specific single analyzed article to Telegram.
        Respects duplicate protection, minimum scores, and pipeline validation.
        """
        with self._open_conn() as conn:
            return send_notification_for_article(
                article_id=article_id,
                config=config,
                conn=conn,
                db_path=self.db_path,
                mark_skipped_if_disabled=mark_skipped_if_disabled,
            )

    def update_heartbeat(self, status: str = "running") -> None:
        """Write monitor heartbeat and process telemetry into the database."""
        pid = os.getpid()
        with self._open_conn() as conn:
            conn.execute(
                """
                INSERT INTO monitor_heartbeat (id, last_heartbeat, status, pid, started_at)
                VALUES (1, CURRENT_TIMESTAMP, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(id) DO UPDATE SET
                    last_heartbeat = CURRENT_TIMESTAMP,
                    status = excluded.status,
                    pid = excluded.pid
                """,
                (status, pid),
            )
            conn.commit()

    def log_heartbeat_summary(self) -> None:
        """Log structured heartbeat metrics."""
        with self._open_conn() as conn:
            c = conn.cursor()
            c.execute("SELECT COUNT(*) as total, SUM(CASE WHEN consecutive_failures == 0 THEN 1 ELSE 0 END) as healthy FROM source_state")
            src_row = c.fetchone()
            total_src = src_row["total"] or 0
            healthy_src = src_row["healthy"] or 0

            c.execute("SELECT COUNT(*) as pending FROM article_pipeline_state WHERE stage IN ('NEW', 'ENRICHED', 'ANALYSIS_PENDING')")
            pending_count = c.fetchone()["pending"] or 0

            c.execute("SELECT COUNT(*) as stored FROM article_pipeline_state WHERE stage = 'STORED'")
            stored_count = c.fetchone()["stored"] or 0

            c.execute("SELECT COUNT(*) as completed FROM article_analysis WHERE status = 'completed'")
            completed_analyses = c.fetchone()["completed"] or 0

            c.execute("SELECT MIN(strftime('%s', next_due_at) - strftime('%s', 'now')) as next_sec FROM source_state")
            next_row = c.fetchone()
            next_due_sec = max(0, int(next_row["next_sec"])) if next_row and next_row["next_sec"] is not None else 0

        logger.info(
            "[HEARTBEAT] Monitor alive | Sources: %d/%d healthy | Pending queue: %d (Stored arXiv: %d) | Analyzed: %d | Next poll in %ds",
            healthy_src,
            total_src,
            pending_count,
            stored_count,
            completed_analyses,
            next_due_sec,
        )

    def sleep_until_next_due_source(self) -> None:
        """Sleep until the next scheduled source is due, waking periodically for heartbeats."""
        with self._open_conn() as conn:
            c = conn.cursor()
            c.execute("SELECT MIN(strftime('%s', next_due_at) - strftime('%s', 'now')) as next_sec FROM source_state")
            row = c.fetchone()
            seconds_to_wait = max(1, int(row["next_sec"])) if row and row["next_sec"] is not None else 60

        # Bound single sleep period by heartbeat interval
        sleep_chunk = min(seconds_to_wait, self.heartbeat_interval)
        logger.debug("[MONITOR] Sleeping for up to %ds (next source in %ds)...", sleep_chunk, seconds_to_wait)

        # Sleep in 1s increments so stop_event is responsive
        start = time.time()
        while time.time() - start < sleep_chunk:
            if self.stop_event.is_set():
                break
            time.sleep(1.0)

    def step(self, force_poll: bool = False, *, run_analysis: bool = True) -> Dict[str, int]:
        """Execute one monitoring cycle (ingestion + arXiv promotion + optional sync analysis + delivery)."""
        inserted = self.poll_due_sources(force_all=force_poll)
        if os.getenv("EVENT_CLUSTERING_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}:
            cluster_unassigned_articles(db_path=self.db_path, limit=self.batch_size)
        if os.getenv("EVENT_ANALYSIS_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}:
            if run_analysis:
                run_event_analysis_cycle(
                    db_path=self.db_path,
                    limit=int(os.getenv("EVENT_ANALYSIS_BATCH_SIZE", "5")),
                    provider=self.analysis_worker.provider,
                )
            else:
                from keeping_up_with_ai.events.analysis import enqueue_pending_events

                enqueue_pending_events(db_path=self.db_path, limit=self.batch_size)
        if os.getenv("RELEVANCE_CLASSIFICATION_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}:
            classify_pending_articles(db_path=self.db_path, limit=self.batch_size)
        promoted = self.select_and_promote_arxiv_articles()
        if run_analysis:
            analyzed = self.process_pending_articles()
        else:
            analyzed = 0
        notified = self.send_notifications()

        now = time.time()
        # Run retention maintenance at most once every 24h in continuous mode
        if now - self._last_retention_time >= 86400:
            try:
                ret = run_retention_maintenance(db_path=self.db_path)
                if ret.get("enabled") and (ret.get("archived") or ret.get("deleted")):
                    logger.info("[RETENTION] archived=%d deleted=%d", ret["archived"], ret["deleted"])
            except Exception as ret_exc:
                logger.warning("[RETENTION] maintenance error: %s", ret_exc)
            self._last_retention_time = now

        analysis_stats = getattr(
            self,
            "last_analysis_stats",
            {"attempted": analyzed, "completed": analyzed, "failed": 0},
        )

        if now - self._last_heartbeat_time >= self.heartbeat_interval:
            self.update_heartbeat("running")
            self.log_heartbeat_summary()
            self._last_heartbeat_time = now

        return {
            "inserted": inserted,
            "promoted": promoted,
            "attempted": analysis_stats.get("attempted", analyzed),
            "analyzed": analyzed,
            "failed": analysis_stats.get("failed", 0),
            "notified": notified,
        }

    def run_continuous(self) -> None:
        """Main monitoring loop with decoupled background analysis worker."""
        self.running = True
        logger.info("[MONITOR] Starting continuous intelligence monitor (PID: %d)", os.getpid())
        self.update_heartbeat("running")
        self.log_heartbeat_summary()
        self._last_heartbeat_time = time.time()

        self.analysis_worker.start()
        try:
            while not self.stop_event.is_set():
                # Analysis runs asynchronously in self.analysis_worker so slow LLM never blocks polling
                self.step(run_analysis=False)
                if not self.stop_event.is_set():
                    self.sleep_until_next_due_source()
        finally:
            logger.info("[MONITOR] Shutdown signal received. Stopping analysis worker...")
            self.analysis_worker.stop(timeout=10.0)
            self.update_heartbeat("stopped")
            self.running = False

    def stop(self) -> None:
        """Signal the monitor and its analysis worker to shut down gracefully."""
        self.stop_event.set()
        self.analysis_worker.stop(timeout=0.1)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Continuous AI News Intelligence Monitor")
    parser.add_argument("--once", action="store_true", help="Run a single monitor cycle and exit.")
    parser.add_argument("--poll-all", action="store_true", help="Force polling of all sources immediately.")
    parser.add_argument("--batch-size", type=int, default=MONITOR_BATCH_SIZE, help="Batch size for pending analysis.")
    parser.add_argument("--max-retries", type=int, default=LLM_MAX_RETRIES, help="Max LLM retry attempts.")
    parser.add_argument("--db-path", type=str, default=None, help="SQLite database path override.")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    monitor = ContinuousMonitor(
        db_path=args.db_path,
        batch_size=args.batch_size,
        max_retries=args.max_retries,
    )

    def handle_signal(sig, frame):
        logger.info("[MONITOR] Caught signal %s. Initiating graceful shutdown...", sig)
        monitor.stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    if args.once:
        logger.info("[MONITOR] Executing single cycle (--once)...")
        results = monitor.step(force_poll=args.poll_all)
        logger.info("[MONITOR] Cycle complete: %s", results)
        monitor.update_heartbeat("stopped")
        return 0

    monitor.run_continuous()
    return 0


if __name__ == "__main__":
    sys.exit(main())
