"""
Event-level multi-source LLM analysis with evidence-fingerprint caching,
strict AnalysisResult validation, and independent deterministic importance.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Optional

from keeping_up_with_ai.database.connection import db_session
from keeping_up_with_ai.llm.cache import InferenceCache, build_cache_key
from keeping_up_with_ai.llm.models import AnalysisRequest
from keeping_up_with_ai.llm.prompts import ANALYSIS_PROMPT_VERSION, ANALYSIS_SCHEMA_VERSION
from keeping_up_with_ai.llm.provider import get_llm_provider
from keeping_up_with_ai.relevance.importance import score_article_importance

logger = logging.getLogger(__name__)


def _build_event_evidence(event_row: dict[str, Any], members: list[dict[str, Any]]) -> tuple[str, str]:
    """Build bounded multi-source evidence text and deterministic SHA-256 fingerprint."""
    lines: list[str] = []
    for idx, m in enumerate(members[:5], start=1):
        src = str(m.get("source") or "Unknown")
        title = str(m.get("title") or "").strip()
        summary = str(m.get("summary") or "").strip()[:450]
        lines.append(f"[Source {idx} - {src}]: {title}. {summary}")
    evidence_text = "\n".join(lines)[:2400]
    fp_raw = f"{event_row['id']}|{len(members)}|" + "|".join(
        f"{m['id']}:{m.get('content_fingerprint') or m['title']}" for m in members[:5]
    )
    return evidence_text, hashlib.sha256(fp_raw.encode("utf-8")).hexdigest()


def analyze_event(
    event_id: int,
    *,
    provider: Any = None,
    db_path: str | Path | None = None,
) -> Optional[dict[str, Any]]:
    """
    Analyze an event using its representative and supporting source articles.
    Caches by `evidence_fingerprint` and never mutates individual source articles.
    """
    with db_session(db_path, readonly=True) as conn:
        ev = conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        if not ev:
            return None
        event_row = dict(ev)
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
                (event_id, event_row.get("representative_article_id")),
            ).fetchall()
        ]
        if not members:
            return None

        evidence_text, ev_fp = _build_event_evidence(event_row, members)
        existing = conn.execute(
            "SELECT * FROM event_analysis WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        if existing and existing["evidence_fingerprint"] == ev_fp and existing["status"] == "completed":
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

    # Authoritative deterministic importance kept separate from generated LLM scores
    det_imp = score_article_importance(
        rep,
        event_source_count=int(event_row.get("source_count") or len({m.get("source") for m in members})),
    )
    why_matters = result.key_points[0] if result.key_points else result.summary

    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO event_analysis (
                event_id, representative_article_id, evidence_fingerprint, status,
                summary, why_it_matters, key_points_json, topics_json, technologies_json,
                models_json, event_type, novelty, importance_score, provider_id, model_id,
                prompt_version, analyzed_at, updated_at
            ) VALUES (?, ?, ?, 'completed', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            ON CONFLICT(event_id) DO UPDATE SET
                representative_article_id = excluded.representative_article_id,
                evidence_fingerprint = excluded.evidence_fingerprint,
                status = 'completed',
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
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                event_id,
                rep.get("id"),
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


def analyze_pending_events(
    *,
    provider: Any = None,
    db_path: str | Path | None = None,
    limit: int = 10,
) -> dict[str, int]:
    """Analyze clustered events that do not yet have completed `event_analysis`."""
    stats = {"processed": 0, "failed": 0}
    with db_session(db_path, readonly=True) as conn:
        rows = conn.execute(
            """
            SELECT e.id
            FROM events e
            LEFT JOIN event_analysis ea ON e.id = ea.event_id
            WHERE COALESCE(e.status, 'active') != 'archived'
              AND (ea.id IS NULL OR ea.status != 'completed')
            ORDER BY e.source_count DESC, e.id DESC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        ).fetchall()
        event_ids = [int(r["id"]) for r in rows]

    for eid in event_ids:
        try:
            res = analyze_event(eid, provider=provider, db_path=db_path)
            if res and res.get("status") == "completed":
                stats["processed"] += 1
        except Exception as exc:
            stats["failed"] += 1
            logger.warning("[EVENT %d] Event analysis failed: %s", eid, exc)
    return stats
