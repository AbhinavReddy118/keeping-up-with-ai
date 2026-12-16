"""
Dedicated SQLite-backed analysis worker.

Decouples slow LLM inference from source polling:
- In continuous mode, runs in a single background daemon thread (`start()` / `stop()`).
- In batch / `--once` mode, `run_batch()` drains up to `batch_size` jobs synchronously.
- Never holds a SQLite write transaction open during HTTP enrichment or LLM inference.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from keeping_up_with_ai.config.settings import LLM_BATCH_SIZE, LLM_MAX_RETRIES
from keeping_up_with_ai.database.connection import db_session
from keeping_up_with_ai.ingestion.enricher import enrich_article, enrich_article_detached

_ORIG_ENRICH_ARTICLE = enrich_article
from keeping_up_with_ai.llm.batch import BatchProcessor
from keeping_up_with_ai.llm.laya_shadow import is_laya_active, run_laya_shadow_triage
from keeping_up_with_ai.llm.readiness import ProviderReadinessChecker
from keeping_up_with_ai.pipeline.jobs import (
    claim_next_analysis_job,
    complete_analysis_job,
    fail_analysis_job,
    recover_expired_leases,
    renew_analysis_lease,
)
from keeping_up_with_ai.pipeline.state import STAGE_INSUFFICIENT_CONTENT, STAGE_NEW
from keeping_up_with_ai.processing.evidence_gate import evaluate_evidence_sufficiency

logger = logging.getLogger(__name__)


class AnalysisWorker:
    """Single-worker analysis consumer for the persistent SQLite job queue."""

    def __init__(
        self,
        *,
        db_path: str | Path | None = None,
        provider: Any = None,
        max_retries: int = LLM_MAX_RETRIES,
        lease_seconds: int = 300,
        poll_interval: float = 2.0,
        enrich: bool = True,
        worker_id: Optional[str] = None,
    ):
        self.db_path = db_path
        self.provider = provider
        self.max_retries = max(0, int(max_retries))
        self.lease_seconds = max(30, int(lease_seconds))
        self.poll_interval = max(0.2, float(poll_interval))
        self.enrich = enrich
        self.worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.batch_processor = BatchProcessor(
            provider=self.provider,
            batch_size=LLM_BATCH_SIZE,
            max_retries=0,  # Queue handles bounded retries with backoff across cycles
            db_path=str(self.db_path) if self.db_path is not None else None,
        )
        self.readiness_checker = ProviderReadinessChecker(
            db_path=str(self.db_path) if self.db_path is not None else None
        )

    def process_one(self) -> Optional[dict[str, Any]]:
        """Claim and process a single queued job. Returns summary dict or None if queue empty."""
        readiness = self.readiness_checker.check(self.batch_processor.provider)
        if not readiness["ready"]:
            logger.warning(
                "[WORKER %s] Provider %s not ready (%s): %s",
                self.worker_id,
                readiness["provider"],
                readiness["status"],
                readiness["reason"],
            )
            return None

        job = claim_next_analysis_job(
            self.worker_id,
            lease_seconds=self.lease_seconds,
            db_path=self.db_path,
        )
        if not job:
            return None

        aid = job["id"]
        pre_stage = job.get("pre_claim_stage", STAGE_NEW)
        t0 = time.monotonic()

        # 1. Webpage enrichment (HTTP fetch runs outside SQLite write lock unless monkeypatched in tests)
        if self.enrich and pre_stage == STAGE_NEW:
            try:
                if enrich_article is not _ORIG_ENRICH_ARTICLE:
                    with db_session(self.db_path) as conn:
                        enriched_rec = enrich_article(aid, conn=conn)
                else:
                    enriched_rec = enrich_article_detached(
                        aid,
                        db_path=str(self.db_path) if self.db_path is not None else None,
                    )
                with db_session(self.db_path) as conn:
                    conn.execute(
                        """
                        UPDATE article_pipeline_state
                        SET enrichment_attempts = enrichment_attempts + 1,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE article_id = ?
                        """,
                        (aid,),
                    )
                st = enriched_rec.get("enrichment_status")
                logger.info("[ARTICLE %d] enrichment status=%s", aid, st)
            except Exception as enrich_exc:
                logger.warning("[ARTICLE %d] enrichment error: %s. Continuing to evidence gate.", aid, enrich_exc)
                with db_session(self.db_path) as conn:
                    conn.execute(
                        """
                        UPDATE article_pipeline_state
                        SET enrichment_attempts = enrichment_attempts + 1,
                            last_error = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE article_id = ?
                        """,
                        (str(enrich_exc), aid),
                    )

        # Reload fresh article record including enriched content
        with db_session(self.db_path, readonly=True) as conn:
            row = conn.execute("SELECT * FROM articles WHERE id = ?", (aid,)).fetchone()
            fresh_art = dict(row) if row else job

        # 1b. Evidence sufficiency gate: never waste LLM inference or assign rel=0 on metadata-only stubs
        gate = evaluate_evidence_sufficiency(fresh_art)
        if not gate["sufficient"]:
            with db_session(self.db_path) as conn:
                conn.execute(
                    """
                    UPDATE article_pipeline_state
                    SET stage = ?,
                        claimed_by = NULL,
                        claimed_at = NULL,
                        lease_expires_at = NULL,
                        last_error = ?,
                        error_type = 'InsufficientEvidence',
                        updated_at = CURRENT_TIMESTAMP
                    WHERE article_id = ? AND stage = 'ANALYZING' AND claimed_by = ?
                    """,
                    (STAGE_INSUFFICIENT_CONTENT, gate["reason"], aid, self.worker_id),
                )
            logger.info("[ARTICLE %d] deferred to %s (%s)", aid, STAGE_INSUFFICIENT_CONTENT, gate["reason"])
            return {
                "article_id": aid,
                "status": "deferred",
                "stage": STAGE_INSUFFICIENT_CONTENT,
                "reason": gate["reason"],
                "latency_ms": round((time.monotonic() - t0) * 1000, 1),
            }

        # 2. Optional Laya shadow triage
        if is_laya_active():
            try:
                laya_result = run_laya_shadow_triage(fresh_art)
                if laya_result:
                    with db_session(self.db_path) as conn:
                        conn.execute(
                            """
                            UPDATE article_pipeline_state
                            SET laya_status = ?,
                                laya_prediction = ?,
                                laya_metadata = ?,
                                updated_at = CURRENT_TIMESTAMP
                            WHERE article_id = ?
                            """,
                            (
                                laya_result.get("status", "completed"),
                                laya_result.get("prediction"),
                                json.dumps(laya_result),
                                aid,
                            ),
                        )
            except Exception as laya_exc:
                logger.warning("[ARTICLE %d] Laya shadow triage failed: %s", aid, laya_exc)

        # 3. LLM analysis with background lease renewal (no DB write lock held during HTTP/Ollama call)
        stop_renew = threading.Event()
        renew_interval = max(1.0, self.lease_seconds / 3.0)

        def _renew_loop() -> None:
            while not stop_renew.wait(renew_interval):
                try:
                    ok = renew_analysis_lease(
                        aid,
                        worker_id=self.worker_id,
                        lease_seconds=self.lease_seconds,
                        db_path=self.db_path,
                    )
                    if not ok:
                        logger.warning("[ARTICLE %d] Lease renewal rejected for worker %s", aid, self.worker_id)
                        break
                except Exception as renew_exc:
                    logger.debug("[ARTICLE %d] Lease renewal error: %s", aid, renew_exc)

        renew_thread = threading.Thread(target=_renew_loop, name=f"lease-{aid}", daemon=True)
        renew_thread.start()
        try:
            with db_session(self.db_path) as conn:
                summary = self.batch_processor.process_single_article(fresh_art, conn=conn)
        except Exception as exc:
            stop_renew.set()
            renew_thread.join(timeout=1.0)
            resulting_stage = fail_analysis_job(
                aid,
                exc,
                worker_id=self.worker_id,
                max_retries=self.max_retries,
                attempts=1,
                db_path=self.db_path,
            )
            return {
                "article_id": aid,
                "status": "failed",
                "stage": resulting_stage,
                "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                "error": str(exc),
            }
        finally:
            stop_renew.set()
            renew_thread.join(timeout=1.0)

        latency_ms = round((time.monotonic() - t0) * 1000, 1)
        if summary["status"] == "completed":
            updated = complete_analysis_job(aid, worker_id=self.worker_id, attempts=1, db_path=self.db_path)
            if not updated:
                logger.warning("[ARTICLE %d] Worker %s lost lease before completing", aid, self.worker_id)
            logger.info(
                "[ARTICLE %d] analysis complete (provider=%s, latency=%.1fms, relevance=%s)",
                aid,
                self.batch_processor.provider.name,
                latency_ms,
                summary.get("relevance_score"),
            )
            return {
                "article_id": aid,
                "status": "completed",
                "stage": "ANALYZED",
                "latency_ms": latency_ms,
                "relevance_score": summary.get("relevance_score"),
            }

        exc_obj = summary.get("exception") or RuntimeError(summary.get("error", "Unknown error"))
        resulting_stage = fail_analysis_job(
            aid,
            exc_obj,
            worker_id=self.worker_id,
            max_retries=self.max_retries,
            attempts=1,
            db_path=self.db_path,
        )
        logger.warning(
            "[ARTICLE %d] analysis failed -> %s (latency=%.1fms, err=%s)",
            aid,
            resulting_stage,
            latency_ms,
            summary.get("error"),
        )
        return {
            "article_id": aid,
            "status": "failed",
            "stage": resulting_stage,
            "latency_ms": latency_ms,
            "error": summary.get("error"),
        }

    def run_batch(self, limit: int = LLM_BATCH_SIZE) -> dict[str, int]:
        """Synchronously process up to `limit` eligible jobs (used by CLI & `--once`)."""
        recover_expired_leases(db_path=self.db_path)
        attempted = 0
        completed = 0
        failed = 0
        for _ in range(max(0, int(limit))):
            if self._stop_event.is_set():
                break
            res = self.process_one()
            if res is None:
                break
            attempted += 1
            if res["status"] == "completed":
                completed += 1
            else:
                failed += 1
        return {"attempted": attempted, "completed": completed, "failed": failed}

    def _loop(self) -> None:
        logger.info("[WORKER %s] Analysis worker started", self.worker_id)
        recover_expired_leases(db_path=self.db_path)
        while not self._stop_event.is_set():
            try:
                res = self.process_one()
                ev_enabled = os.getenv("EVENT_ANALYSIS_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
                ev_res = None
                if ev_enabled and not self._stop_event.is_set():
                    from keeping_up_with_ai.events.analysis import enqueue_pending_events, process_one_event_job
                    from keeping_up_with_ai.events.jobs import recover_expired_event_leases

                    recover_expired_event_leases(db_path=self.db_path)
                    enqueue_pending_events(db_path=self.db_path, limit=10)
                    ev_res = process_one_event_job(
                        worker_id=f"ev-{self.worker_id}",
                        provider=self.provider,
                        lease_seconds=self.lease_seconds,
                        max_retries=self.max_retries,
                        db_path=self.db_path,
                    )
                if res is None and ev_res is None:
                    self._stop_event.wait(self.poll_interval)
            except Exception as exc:
                logger.exception("[WORKER %s] Unexpected error in worker loop: %s", self.worker_id, exc)
                self._stop_event.wait(self.poll_interval)
        logger.info("[WORKER %s] Analysis worker stopped", self.worker_id)

    def start(self) -> None:
        """Start the background worker thread if not already running."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name=f"analysis-{self.worker_id}", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Signal graceful stop and wait for the current job to finish (up to `timeout`)."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
