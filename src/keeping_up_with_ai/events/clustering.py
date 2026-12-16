"""
Incremental semantic + contextual event clustering engine.

Combines:
- Bounded active-event candidate retrieval (avoiding O(N^2) historical scans)
- Vectorized cosine similarity (centroid + representative article drift guard)
- Contextual entity compatibility checks (model/product & arXiv conflict rejection)
- Idempotent, atomic SQLite persistence
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from keeping_up_with_ai.database.connection import db_session
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.embeddings.similarity import (
    batch_cosine_similarities,
    cosine_similarity,
    deserialize_vector,
    l2_normalize,
    serialize_vector,
)
from keeping_up_with_ai.events.jobs import enqueue_or_refresh_event_job
from keeping_up_with_ai.events.lifecycle import EVENT_ACTIVE, EVENT_PROVISIONAL
from keeping_up_with_ai.events.matching import (
    evaluate_contextual_compatibility,
    evaluate_temporal_compatibility,
    extract_event_signals,
)

logger = logging.getLogger(__name__)

ALGORITHM_VERSION = "2.0"


def default_thresholds_for_model(model_name: str) -> tuple[float, float]:
    """Return calibrated `(similarity_threshold, rep_min_similarity)` for an embedding model."""
    m = (model_name or "").strip().lower()
    if "bge-" in m:
        return 0.80, 0.68
    if "e5-" in m:
        return 0.76, 0.64
    if "minilm" in m:
        return 0.62, 0.50
    return 0.52, 0.42


class IncrementalEventClusterer:
    """Assigns deduplicated articles incrementally to coherent events."""

    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        *,
        db_path: str | Path | None = None,
        similarity_threshold: Optional[float] = None,
        rep_min_similarity: Optional[float] = None,
        window_hours: int = 72,
        research_window_hours: int = 168,
        max_active_candidates: int = 300,
    ):
        self.embedding_service = embedding_service or EmbeddingService(db_path=db_path)
        self.db_path = db_path
        def_sim, def_rep = default_thresholds_for_model(self.embedding_service.provider.model_name)
        self.similarity_threshold = float(def_sim if similarity_threshold is None else similarity_threshold)
        self.rep_min_similarity = float(def_rep if rep_min_similarity is None else rep_min_similarity)
        self.window_hours = max(1, int(window_hours))
        self.research_window_hours = max(self.window_hours, int(research_window_hours))
        self.max_active_candidates = max(1, int(max_active_candidates))

    def assign_article(
        self,
        article: dict[str, Any],
        *,
        vector: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        """
        Idempotently assign `article` to an existing compatible event or create a new event.
        """
        aid = int(article["id"])
        provider = self.embedding_service.provider

        # 0. Idempotency check: already assigned?
        with db_session(self.db_path, readonly=True) as ro_conn:
            existing = ro_conn.execute(
                "SELECT event_id, assignment_similarity, assignment_reason FROM event_articles WHERE article_id = ?",
                (aid,),
            ).fetchone()
            if existing:
                return {
                    "article_id": aid,
                    "event_id": int(existing["event_id"]),
                    "created_new": False,
                    "similarity": existing["assignment_similarity"],
                    "reason": existing["assignment_reason"],
                    "already_assigned": True,
                }

        # 1. Generate or fetch embedding outside write transaction
        if vector is None:
            vec, _ = self.embedding_service.get_or_create_embedding(article)
        else:
            vec = l2_normalize(vector)

        art_signals = extract_event_signals(article)
        pub_ts = article.get("published_at") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # 2. Retrieve bounded active/provisional events matching same embedding model
        with db_session(self.db_path, readonly=True) as ro_conn:
            events_rows = ro_conn.execute(
                """
                SELECT e.id, e.representative_article_id, e.event_title, e.centroid_blob,
                       e.embedding_dim, e.primary_org, e.primary_model,
                       e.first_seen_at, e.last_seen_at, e.article_count,
                       rep.title as rep_title, rep.summary as rep_summary,
                       rep.source as rep_source, rep.link as rep_link,
                       emb.vector_blob as rep_blob
                FROM events e
                LEFT JOIN articles rep ON e.representative_article_id = rep.id
                LEFT JOIN article_embeddings emb ON rep.id = emb.article_id
                     AND emb.model_name = e.model_name AND emb.model_revision = e.model_revision
                WHERE e.status IN (?, ?)
                  AND e.model_name = ?
                  AND e.model_revision = ?
                  AND e.embedding_dim = ?
                ORDER BY e.id DESC
                LIMIT ?
                """,
                (
                    EVENT_ACTIVE,
                    EVENT_PROVISIONAL,
                    provider.model_name,
                    provider.model_revision,
                    provider.dimension,
                    self.max_active_candidates,
                ),
            ).fetchall()

        best_event: Optional[dict[str, Any]] = None
        best_score = -1.0

        if events_rows:
            valid_rows = [r for r in events_rows if r["centroid_blob"] is not None]
            if valid_rows:
                centroids = np.stack(
                    [deserialize_vector(r["centroid_blob"], provider.dimension) for r in valid_rows]
                )
                sims = batch_cosine_similarities(vec, centroids)

                # Evaluate top-10 semantic candidates with drift guard + contextual matching
                top_indices = np.argsort(-sims)[:10]
                for idx in top_indices:
                    row = valid_rows[int(idx)]
                    cent_sim = float(sims[int(idx)])

                    # Drift guard against representative article vector if available
                    rep_sim = cent_sim
                    if row["rep_blob"] is not None:
                        rep_vec = deserialize_vector(row["rep_blob"], provider.dimension)
                        rep_sim = cosine_similarity(vec, rep_vec)

                    evt_signals = extract_event_signals(
                        {
                            "title": row["rep_title"] or row["event_title"],
                            "summary": row["rep_summary"] or "",
                            "source": row["rep_source"] or "",
                            "link": row["rep_link"] or "",
                        }
                    )
                    compat = evaluate_contextual_compatibility(art_signals, evt_signals)
                    if not compat["compatible"]:
                        continue

                    # Temporal compatibility check (72h default, 168h for research or explicit model/arXiv match)
                    temp = evaluate_temporal_compatibility(
                        pub_ts,
                        row["first_seen_at"],
                        row["last_seen_at"],
                        base_window_hours=self.window_hours,
                        research_window_hours=self.research_window_hours,
                        is_research=bool(art_signals.get("is_research") or evt_signals.get("is_research")),
                        has_explicit_match=bool(compat.get("explicit_match")),
                    )
                    if not temp["compatible"]:
                        continue

                    # Cluster cohesion / abnormal growth guard for larger clusters
                    article_count = int(row["article_count"] or 1)
                    eff_rep_min = self.rep_min_similarity
                    eff_sim_min = self.similarity_threshold
                    if article_count >= 5 and not compat.get("explicit_match"):
                        eff_rep_min = min(0.95, eff_rep_min + 0.04)
                        eff_sim_min = min(0.95, eff_sim_min + min(0.05, 0.01 * (article_count - 4)))

                    if rep_sim < eff_rep_min:
                        continue

                    adjusted = cent_sim + compat["score_bonus"]
                    if adjusted >= eff_sim_min and adjusted > best_score:
                        best_score = adjusted
                        best_event = {
                            "row": row,
                            "centroid_sim": cent_sim,
                            "adjusted_score": adjusted,
                            "reason": compat["reason"],
                        }

        # 3. Atomic assignment or singleton event creation
        with db_session(self.db_path) as w_conn:
            w_conn.execute("BEGIN IMMEDIATE")
            # Re-check idempotency inside immediate write lock
            dup = w_conn.execute(
                "SELECT event_id FROM event_articles WHERE article_id = ?",
                (aid,),
            ).fetchone()
            if dup:
                return {
                    "article_id": aid,
                    "event_id": int(dup["event_id"]),
                    "created_new": False,
                    "similarity": 1.0,
                    "reason": "already_assigned",
                    "already_assigned": True,
                }

            if best_event is not None:
                erow = best_event["row"]
                eid = int(erow["id"])
                old_count = int(erow["article_count"])
                old_centroid = deserialize_vector(erow["centroid_blob"], provider.dimension)
                new_centroid = l2_normalize((old_centroid * old_count) + vec)

                w_conn.execute(
                    """
                    INSERT INTO event_articles (
                        event_id, article_id, assignment_similarity, assignment_reason, algorithm_version
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (eid, aid, round(best_event["centroid_sim"], 4), best_event["reason"], ALGORITHM_VERSION),
                )

                src_count = w_conn.execute(
                    """
                    SELECT COUNT(DISTINCT a.source)
                    FROM event_articles ea
                    JOIN articles a ON ea.article_id = a.id
                    WHERE ea.event_id = ?
                    """,
                    (eid,),
                ).fetchone()[0]

                w_conn.execute(
                    """
                    UPDATE events
                    SET centroid_blob = ?,
                        article_count = article_count + 1,
                        source_count = ?,
                        status = ?,
                        last_seen_at = CASE WHEN last_seen_at IS NULL OR ? > last_seen_at THEN ? ELSE last_seen_at END,
                        first_seen_at = CASE WHEN first_seen_at IS NULL OR ? < first_seen_at THEN ? ELSE first_seen_at END,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (
                        serialize_vector(new_centroid),
                        int(src_count),
                        EVENT_ACTIVE,
                        pub_ts,
                        pub_ts,
                        pub_ts,
                        pub_ts,
                        eid,
                    ),
                )
                enqueue_or_refresh_event_job(eid, conn=w_conn)
                return {
                    "article_id": aid,
                    "event_id": eid,
                    "created_new": False,
                    "similarity": round(best_event["centroid_sim"], 4),
                    "reason": best_event["reason"],
                    "already_assigned": False,
                }

            # Create new provisional singleton event
            primary_org = art_signals["orgs"][0] if art_signals["orgs"] else None
            primary_model = art_signals["models"][0] if art_signals["models"] else None
            cur = w_conn.execute(
                """
                INSERT INTO events (
                    representative_article_id, event_title, centroid_blob, embedding_dim,
                    model_name, model_revision, primary_org, primary_model,
                    first_seen_at, last_seen_at, article_count, source_count, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?)
                """,
                (
                    aid,
                    article["title"],
                    serialize_vector(vec),
                    provider.dimension,
                    provider.model_name,
                    provider.model_revision,
                    primary_org,
                    primary_model,
                    pub_ts,
                    pub_ts,
                    EVENT_PROVISIONAL,
                ),
            )
            new_eid = int(cur.lastrowid)
            w_conn.execute(
                """
                INSERT INTO event_articles (
                    event_id, article_id, assignment_similarity, assignment_reason, algorithm_version
                ) VALUES (?, ?, 1.0, 'new_singleton_event', ?)
                """,
                (new_eid, aid, ALGORITHM_VERSION),
            )
            enqueue_or_refresh_event_job(new_eid, conn=w_conn)
            return {
                "article_id": aid,
                "event_id": new_eid,
                "created_new": True,
                "similarity": 1.0,
                "reason": "new_singleton_event",
                "already_assigned": False,
            }
