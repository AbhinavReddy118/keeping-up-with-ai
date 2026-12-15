"""
Event-level multi-source LLM analysis with persistent job queue integration,
evidence-fingerprint invalidation, stale-worker fencing, and lease renewal.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

from keeping_up_with_ai.database.connection import db_session
from keeping_up_with_ai.events.jobs import (
    EVENT_STAGE_ANALYZING,
    EVENT_STAGE_COMPLETED,
    EVENT_STAGE_STALE,
    claim_next_event_job,
    compute_event_evidence_fingerprint,
    enqueue_or_refresh_event_job,
    fail_event_job,
    recover_expired_event_leases,
    renew_event_lease,
)
from keeping_up_with_ai.llm.cache import InferenceCache, build_cache_key
from keeping_up_with_ai.llm.models import AnalysisRequest
from keeping_up_with_ai.llm.prompts import ANALYSIS_PROMPT_VERSION, ANALYSIS_SCHEMA_VERSION
from keeping_up_with_ai.llm.provider import get_llm_provider
from keeping_up_with_ai.relevance.importance import score_article_importance

logger = logging.getLogger(__name__)


def analyze_event(
    event_id: int,
    *,
    provider: Any = None,
    db_path: str | Path | None = None,
    worker_id: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """
    Analyze an event using its representative and supporting source articles.
    Caches by `evidence_fingerprint`, guards against obsolete writes when evidence
    changes mid-inference, and never mutates individual source articles.
    """
    with db_session(db_path, readonly=True) as conn:
        ev = conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        if not ev:
            return None
        event_row = dict(ev)
        ev_info = compute_event_evidence_fingerprint(conn, event_id)
        if ev_info is None:
            return None
        evidence_text, ev_fp, rep_id = ev_info

        members = [
            dict(r)
            for r in conn.execute(
                """
                SELECT a.*
                FROM event_articles ea
                JOIN articles a ON ea.article_id = a.id
                WHERE ea.event_id = ?
                ORDER BY (a.id = COALESCE(?, a.id)) DESC, a.id ASC
                """,
                (event_id, rep_id),
            ).fetchall()
        ]
        existing = conn.execute(
            "SELECT status, stage, evidence_fingerprint FROM event_analysis WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        if (
            existing
            and existing["evidence_fingerprint"] == ev_fp
            and existing["status"] == "completed"
            and existing["stage"] == EVENT_STAGE_COMPLETED
        ):
            return {"event_id": event_id, "status": "completed", "cache_hit": True}

    active_provider = provider or get_llm_provider()
    rep = members[0]
    prov_id = getattr(active_provider, "name", "unknown")
    model_id = getattr(active_provider, "model", "default")

    cache = InferenceCache(db_path=db_path)
    ck = build_cache_key(
        evidence_fingerprint=ev_fp,
        task_id="event_analysis",
        prompt_version=ANALYSIS_PROMPT_VERSION,
        schema_version=ANALYSIS_SCHEMA_VERSION,
        provider_id=prov_id,
        model_id=model_id,
    )
    result = cache.get(ck)
    cache_hit = result is not None
    if result is None:
        req = AnalysisRequest(
            title=event_row["event_title"],
            link=rep.get("link") or "https://event.local",
            source=f"{len(members)} sources ({rep.get('source', 'AI News')})",
            summary=evidence_text,
            published_at=event_row.get("last_seen_at") or rep.get("published_at"),
            article_id=rep.get("id"),
            model=model_id,
        )
        result = active_provider.analyze(req)
        cache.put(
            cache_key=ck,
            article_id=rep.get("id"),
            evidence_fingerprint=ev_fp,
            task_id="event_analysis",
            prompt_version=ANALYSIS_PROMPT_VERSION,
            schema_version=ANALYSIS_SCHEMA_VERSION,
            provider_id=result.provider_id or prov_id,
            model_id=result.model_id or model_id,
            result=result,
        )

    det_imp = score_article_importance(
        rep,
        event_source_count=int(event_row.get("source_count") or len({m.get("source") for m in members})),
    )
    why_matters = result.key_points[0] if result.key_points else result.summary

    with db_session(db_path) as conn:
        # Stale-evidence & stale-worker check inside write transaction
        latest_info = compute_event_evidence_fingerprint(conn, event_id)
        if latest_info is not None and latest_info[1] != ev_fp:
            conn.execute(
                """
                UPDATE event_analysis
                SET stage = ?, status = 'stale', queued_evidence_fingerprint = ?,
                    claimed_by = NULL, claimed_at = NULL, lease_expires_at = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE event_id = ?
                """,
                (EVENT_STAGE_STALE, latest_info[1], event_id),
            )
            return {"event_id": event_id, "status": "stale_superseded", "cache_hit": cache_hit}

        if worker_id is not None:
            row = conn.execute(
                "SELECT stage, claimed_by FROM event_analysis WHERE event_id = ?",
                (event_id,),
            ).fetchone()
            if row and (row["stage"] != EVENT_STAGE_ANALYZING or row["claimed_by"] != worker_id):
                return {"event_id": event_id, "status": "lease_lost", "cache_hit": cache_hit}

        conn.execute(
            """
            INSERT INTO event_analysis (
                event_id, representative_article_id, evidence_fingerprint, status, stage,
                queued_evidence_fingerprint, summary, why_it_matters, key_points_json,
                topics_json, technologies_json, models_json, event_type, novelty,
                importance_score, provider_id, model_id, prompt_version,
                claimed_by, claimed_at, lease_expires_at, next_retry_at, last_error, error_type,
                analyzed_at, updated_at
            ) VALUES (?, ?, ?, 'completed', 'COMPLETED', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            ON CONFLICT(event_id) DO UPDATE SET
                representative_article_id = excluded.representative_article_id,
                evidence_fingerprint = excluded.evidence_fingerprint,
                status = 'completed',
                stage = 'COMPLETED',
                queued_evidence_fingerprint = excluded.queued_evidence_fingerprint,
                summary = excluded.summary,
                why_it_matters = excluded.why_it_matters,
                key_points_json = excluded.key_points_json,
                topics_json = excluded.topics_json,
                technologies_json = excluded.technologies_json,
                models_json = excluded.models_json,
                event_type = excluded.event_type,
                novelty = excluded.novelty,
                importance_score = excluded.importance_score,
                provider_id = excluded.provider_id,
                model_id = excluded.model_id,
                prompt_version = excluded.prompt_version,
                claimed_by = NULL,
                claimed_at = NULL,
                lease_expires_at = NULL,
                next_retry_at = NULL,
                last_error = NULL,
                error_type = NULL,
                analyzed_at = CURRENT_TIMESTAMP,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                event_id,
                rep.get("id"),
                ev_fp,
                ev_fp,
                result.summary,
                why_matters,
                json.dumps(result.key_points),
                json.dumps(result.topics),
                json.dumps(result.technologies),
                json.dumps(result.models),
                result.event_type,
                result.novelty,
                det_imp.importance_score,
                result.provider_id or prov_id,
                result.model_id or model_id,
                result.prompt_version,
            ),
        )

    return {
        "event_id": event_id,
        "status": "completed",
        "cache_hit": cache_hit,
        "importance_score": det_imp.importance_score,
    }


def enqueue_pending_events(*, db_path: str | Path | None = None, limit: int = 50) -> int:
    """Enqueue or refresh `event_analysis` jobs for active events."""
    with db_session(db_path, readonly=True) as conn:
        eids = [
            int(r["id"])
            for r in conn.execute(
                """
                SELECT e.id FROM events e
                LEFT JOIN event_analysis ea ON e.id = ea.event_id
                WHERE COALESCE(e.status, 'active') != 'archived'
                  AND (ea.id IS NULL OR ea.stage IN ('PENDING', 'STALE'))
                ORDER BY e.source_count DESC, e.id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        ]
    queued = 0
    for eid in eids:
        st = enqueue_or_refresh_event_job(eid, db_path=db_path)
        if st in {"PENDING", "STALE"}:
            queued += 1
    return queued


def process_one_event_job(
    *,
    worker_id: Optional[str] = None,
    provider: Any = None,
    lease_seconds: int = 300,
    max_retries: int = 2,
    db_path: str | Path | None = None,
) -> Optional[dict[str, Any]]:
    """Claim and process a single queued event job with background lease renewal."""
    wid = worker_id or f"event-worker-{uuid.uuid4().hex[:8]}"
    job = claim_next_event_job(wid, lease_seconds=lease_seconds, db_path=db_path)
    if not job:
        return None

    eid = int(job["event_id"])
    stop_renew = threading.Event()
    renew_interval = max(1.0, lease_seconds / 3.0)

    def _renew_loop() -> None:
        while not stop_renew.wait(renew_interval):
            try:
                if not renew_event_lease(eid, worker_id=wid, lease_seconds=lease_seconds, db_path=db_path):
                    break
            except Exception:
                break

    rt = threading.Thread(target=_renew_loop, name=f"ev-lease-{eid}", daemon=True)
    rt.start()
    try:
        res = analyze_event(eid, provider=provider, db_path=db_path, worker_id=wid)
        return res or {"event_id": eid, "status": "skipped"}
    except Exception as exc:
        stage = fail_event_job(eid, exc, worker_id=wid, max_retries=max_retries, db_path=db_path)
        return {"event_id": eid, "status": "failed", "stage": stage, "error": str(exc)}
    finally:
        stop_renew.set()
        rt.join(timeout=1.0)


def analyze_pending_events(
    *,
    provider: Any = None,
    db_path: str | Path | None = None,
    limit: int = 10,
    max_retries: int = 2,
) -> dict[str, int]:
    """Enqueue and process up to `limit` pending/stale event jobs safely."""
    recover_expired_event_leases(db_path=db_path)
    enqueue_pending_events(db_path=db_path, limit=max(limit, 50))
    stats = {"processed": 0, "failed": 0}
    for _ in range(max(1, int(limit))):
        res = process_one_event_job(provider=provider, db_path=db_path, max_retries=max_retries)
        if res is None:
            break
        if res.get("status") == "completed":
            stats["processed"] += 1
        elif res.get("status") == "failed":
            stats["failed"] += 1
    return stats
