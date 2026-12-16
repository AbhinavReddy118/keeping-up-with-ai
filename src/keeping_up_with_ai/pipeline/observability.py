"""
Lightweight SQLite-backed runtime observability and diagnostics (Phase 4.3d).

Computes operational metrics without external paid monitoring infrastructure:
- Source freshness & failure state
- Queue & waiting-provider counts
- Provider health / circuit-breaker state
- Enrichment failure & insufficient-content rates
- Event cluster-size distribution, largest cluster, and mean cohesion
- Throughput & estimated backlog clearance time
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from keeping_up_with_ai.database.connection import db_session
from keeping_up_with_ai.pipeline.state import (
    STAGE_INSUFFICIENT_CONTENT,
    STAGE_NEW,
    STAGE_RETRY_WAIT,
    STAGE_WAITING_PROVIDER,
)


def collect_runtime_metrics(db_path: str | Path | None = None) -> dict[str, Any]:
    """Collect read-only operational diagnostics from the SQLite database."""
    with db_session(db_path, readonly=True) as conn:
        total_articles = int(conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0])
        quarantined = int(
            conn.execute("SELECT COUNT(*) FROM articles WHERE quality_status = 'quarantined' OR quality_reason = 'stale_article'").fetchone()[0]
        )

        stage_rows = conn.execute(
            "SELECT stage, COUNT(*) AS cnt FROM article_pipeline_state GROUP BY stage"
        ).fetchall()
        stages = {str(r["stage"]): int(r["cnt"]) for r in stage_rows}

        enrich_rows = conn.execute(
            "SELECT COALESCE(enrichment_status, 'unknown') AS st, COUNT(*) AS cnt FROM articles GROUP BY st"
        ).fetchall()
        enrichment = {str(r["st"]): int(r["cnt"]) for r in enrich_rows}
        enrich_attempted = sum(
            enrichment.get(k, 0) for k in ("enriched", "failed", "not_needed")
        )
        enrich_failure_rate = (
            round(enrichment.get("failed", 0) / enrich_attempted, 4) if enrich_attempted else 0.0
        )

        queued_total = sum(stages.values())
        insufficient_rate = (
            round(stages.get(STAGE_INSUFFICIENT_CONTENT, 0) / queued_total, 4) if queued_total else 0.0
        )

        # Provider health
        providers = [
            dict(r)
            for r in conn.execute(
                "SELECT provider_id, circuit_state, consecutive_failures, cooldown_until, last_error_type, last_success_at, avg_latency_ms FROM provider_health"
            ).fetchall()
        ]

        # Event cluster distribution & cohesion
        ev_sizes = [
            int(r["article_count"])
            for r in conn.execute("SELECT article_count FROM events").fetchall()
        ]
        size_dist = dict(sorted(Counter(ev_sizes).items()))
        largest_cluster = max(ev_sizes, default=0)

        sim_rows = conn.execute(
            "SELECT assignment_similarity FROM event_articles WHERE assignment_reason != 'new_singleton_event'"
        ).fetchall()
        mean_cohesion = (
            round(sum(float(r["assignment_similarity"]) for r in sim_rows) / len(sim_rows), 4)
            if sim_rows
            else 1.0
        )

        # Source freshness
        sources = [
            dict(r)
            for r in conn.execute(
                "SELECT source_name, last_success_at, consecutive_failures, last_error FROM source_state ORDER BY source_name"
            ).fetchall()
        ]

        # Analysis throughput estimate (completed analyses per hour over recent 24h)
        recent_completed = int(
            conn.execute(
                "SELECT COUNT(*) FROM article_analysis WHERE status = 'completed' AND updated_at >= datetime('now', '-24 hours')"
            ).fetchone()[0]
        )
        awaiting_analysis = (
            stages.get(STAGE_NEW, 0)
            + stages.get(STAGE_RETRY_WAIT, 0)
            + stages.get(STAGE_WAITING_PROVIDER, 0)
        )
        est_hours_to_clear = (
            round(awaiting_analysis / (recent_completed / 24.0), 2)
            if recent_completed > 0
            else None
        )

    return {
        "articles": {
            "total": total_articles,
            "quarantined": quarantined,
            "queued_total": queued_total,
            "stages": stages,
            "awaiting_analysis": awaiting_analysis,
            "waiting_provider": stages.get(STAGE_WAITING_PROVIDER, 0),
            "retry_wait": stages.get(STAGE_RETRY_WAIT, 0),
            "insufficient_content": stages.get(STAGE_INSUFFICIENT_CONTENT, 0),
            "insufficient_content_rate": insufficient_rate,
        },
        "enrichment": {
            "counts": enrichment,
            "failure_rate": enrich_failure_rate,
        },
        "events": {
            "event_count": len(ev_sizes),
            "largest_cluster_size": largest_cluster,
            "cluster_size_distribution": size_dist,
            "mean_cohesion": mean_cohesion,
        },
        "providers": providers,
        "sources": sources,
        "throughput": {
            "completed_last_24h": recent_completed,
            "estimated_backlog_hours": est_hours_to_clear,
        },
    }
