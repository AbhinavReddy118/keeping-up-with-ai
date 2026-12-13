"""
Persistent relevance classification, event-level aggregation, selective inference
decision logging, and user feedback recording.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any, Optional

from keeping_up_with_ai.config import settings
from keeping_up_with_ai.database.connection import db_session
from keeping_up_with_ai.relevance.classifier import (
    MockRelevanceClassifier,
    RelevancePrediction,
    SklearnRelevanceClassifier,
)
from keeping_up_with_ai.relevance.importance import ImportanceAssessment, score_article_importance
from keeping_up_with_ai.relevance.policy import (
    DECISION_ANALYZE_HIGH_PRIORITY,
    DECISION_ANALYZE_STANDARD,
    InferenceDecision,
    decide_selective_inference,
)
from keeping_up_with_ai.relevance.preprocessing import build_relevance_input

logger = logging.getLogger(__name__)


def get_relevance_classifier(
    *,
    provider: Optional[str] = None,
    artifact_dir: str | Path | None = None,
) -> Any:
    """Resolve configured relevance classifier (`mock` or `sklearn`) safely."""
    prov = (provider or settings.RELEVANCE_CLASSIFIER_PROVIDER).strip().lower()
    if prov == "sklearn":
        target = Path(artifact_dir or settings.RELEVANCE_ARTIFACT_DIR)
        if target.exists() and (target / "manifest.json").exists():
            return SklearnRelevanceClassifier.load(target)
        logger.warning("Sklearn relevance artifact not found at %s; falling back to mock", target)
    return MockRelevanceClassifier()


class RelevanceService:
    """Evaluates article/event relevance, importance, and selective inference decisions."""

    def __init__(
        self,
        classifier: Any = None,
        *,
        db_path: str | Path | None = None,
        shadow_mode: Optional[bool] = None,
        low_threshold: float = 0.25,
        high_threshold: float = 0.60,
        skip_threshold: float = 0.15,
    ):
        self.classifier = classifier if classifier is not None else get_relevance_classifier()
        self.db_path = db_path
        self.shadow_mode = settings.RELEVANCE_SHADOW_MODE if shadow_mode is None else bool(shadow_mode)
        self.low_threshold = float(low_threshold)
        self.high_threshold = float(high_threshold)
        self.skip_threshold = float(skip_threshold)

    def evaluate_article(
        self,
        article: dict[str, Any],
        *,
        event_source_count: int = 1,
    ) -> dict[str, Any]:
        """
        Evaluate relevance + importance + selective inference for one article.
        Reuses cached `article_relevance` row if `(article_id, model_id, model_version, input_fingerprint)` matches.
        """
        aid = int(article["id"])
        _, input_fp = build_relevance_input(article)
        model_id = getattr(self.classifier, "model_id", "unknown")
        model_ver = getattr(self.classifier, "model_version", "0")

        cached_pred: Optional[RelevancePrediction] = None
        with db_session(self.db_path, readonly=True) as ro_conn:
            row = ro_conn.execute(
                """
                SELECT predicted_label, relevance_score, confidence, input_fingerprint
                FROM article_relevance
                WHERE article_id = ? AND model_id = ? AND model_version = ?
                """,
                (aid, model_id, model_ver),
            ).fetchone()
            if row and row["input_fingerprint"] == input_fp:
                cached_pred = RelevancePrediction(
                    predicted_label=str(row["predicted_label"]),
                    relevance_score=float(row["relevance_score"]),
                    confidence=float(row["confidence"]),
                    raw_score=float(row["relevance_score"]),
                    model_id=model_id,
                    model_version=model_ver,
                    input_fingerprint=input_fp,
                )

        prediction = cached_pred
        cache_hit = cached_pred is not None
        if prediction is None:
            try:
                prediction = self.classifier.predict_article(article)
            except Exception as exc:
                logger.warning("[ARTICLE %s] Relevance classification failed: %s", aid, exc)
                prediction = None

        importance: ImportanceAssessment = score_article_importance(
            article,
            event_source_count=event_source_count,
        )
        decision: InferenceDecision = decide_selective_inference(
            prediction,
            importance,
            low_threshold=self.low_threshold,
            high_threshold=self.high_threshold,
            skip_threshold=self.skip_threshold,
            shadow_mode=self.shadow_mode,
        )

        with db_session(self.db_path) as w_conn:
            if prediction is not None and not cache_hit:
                w_conn.execute(
                    """
                    INSERT INTO article_relevance (
                        article_id, model_id, model_version, input_fingerprint,
                        predicted_label, relevance_score, confidence, importance_score,
                        importance_label, decision_reason, predicted_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(article_id, model_id, model_version) DO UPDATE SET
                        input_fingerprint = excluded.input_fingerprint,
                        predicted_label = excluded.predicted_label,
                        relevance_score = excluded.relevance_score,
                        confidence = excluded.confidence,
                        importance_score = excluded.importance_score,
                        importance_label = excluded.importance_label,
                        decision_reason = excluded.decision_reason,
                        predicted_at = CURRENT_TIMESTAMP
                    """,
                    (
                        aid,
                        prediction.model_id,
                        prediction.model_version,
                        prediction.input_fingerprint,
                        prediction.predicted_label,
                        prediction.relevance_score,
                        prediction.confidence,
                        importance.importance_score,
                        importance.importance_label,
                        ",".join(importance.reason_codes),
                    ),
                )

            w_conn.execute(
                """
                INSERT INTO inference_decisions (
                    article_id, event_id, proposed_decision, applied_decision,
                    decision_reason, policy_version, model_id, model_version,
                    shadow_mode, created_at
                ) VALUES (?, NULL, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(article_id) DO UPDATE SET
                    proposed_decision = excluded.proposed_decision,
                    applied_decision = excluded.applied_decision,
                    decision_reason = excluded.decision_reason,
                    policy_version = excluded.policy_version,
                    model_id = excluded.model_id,
                    model_version = excluded.model_version,
                    shadow_mode = excluded.shadow_mode,
                    created_at = CURRENT_TIMESTAMP
                """,
                (
                    aid,
                    decision.proposed_decision,
                    decision.applied_decision,
                    decision.decision_reason,
                    decision.policy_version,
                    model_id,
                    model_ver,
                    1 if decision.shadow_mode else 0,
                ),
            )

            # Update queue priority when still pending (never mutate completed/analyzing stages)
            w_conn.execute(
                """
                UPDATE article_pipeline_state
                SET priority = ?, updated_at = CURRENT_TIMESTAMP
                WHERE article_id = ?
                  AND stage IN ('NEW', 'ENRICHED', 'STORED', 'ANALYSIS_PENDING')
                """,
                (decision.queue_priority, aid),
            )

        return {
            "article_id": aid,
            "cache_hit": cache_hit,
            "prediction": prediction,
            "importance": importance,
            "decision": decision,
        }


def evaluate_event_relevance(
    event_id: int,
    *,
    db_path: str | Path | None = None,
) -> Optional[dict[str, Any]]:
    """
    Aggregate event-level relevance from member `article_relevance` rows using max
    credible score (avoiding averaging away important evidence) and source diversity.
    """
    with db_session(db_path) as conn:
        ev = conn.execute(
            "SELECT id, source_count, model_name, model_revision FROM events WHERE id = ?",
            (event_id,),
        ).fetchone()
        if not ev:
            return None

        rows = conn.execute(
            """
            SELECT ar.relevance_score, ar.importance_score, ar.model_id, ar.model_version
            FROM event_articles ea
            JOIN article_relevance ar ON ea.article_id = ar.article_id
            WHERE ea.event_id = ?
            """,
            (event_id,),
        ).fetchall()
        if not rows:
            return None

        max_rel = max(float(r["relevance_score"]) for r in rows)
        max_imp = max(float(r["importance_score"]) for r in rows)
        src_count = int(ev["source_count"] or 1)
        diverse_bonus = min(0.10, 0.03 * max(0, src_count - 1))
        agg_imp = min(1.0, round(max_imp + diverse_bonus, 4))
        model_ver = f"{rows[0]['model_id']}@{rows[0]['model_version']}"
        ev_ver = f"articles={len(rows)};sources={src_count}"

        conn.execute(
            """
            INSERT INTO event_relevance (
                event_id, evidence_version, model_version, aggregated_relevance,
                importance_score, decided_at
            ) VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(event_id) DO UPDATE SET
                evidence_version = excluded.evidence_version,
                model_version = excluded.model_version,
                aggregated_relevance = excluded.aggregated_relevance,
                importance_score = excluded.importance_score,
                decided_at = CURRENT_TIMESTAMP
            """,
            (event_id, ev_ver, model_ver, round(max_rel, 4), agg_imp),
        )
        return {
            "event_id": event_id,
            "aggregated_relevance": round(max_rel, 4),
            "importance_score": agg_imp,
            "evidence_version": ev_ver,
        }


def record_user_feedback(
    article_id: int,
    feedback_type: str,
    *,
    notes: str = "",
    db_path: str | Path | None = None,
) -> int:
    """Persist user feedback separately from independently labeled evaluation datasets."""
    allowed = {
        "relevant",
        "irrelevant",
        "useful",
        "not_useful",
        "incorrect_category",
        "incorrect_cluster",
    }
    clean_type = feedback_type.strip().lower()
    if clean_type not in allowed:
        raise ValueError(f"Unsupported feedback_type '{feedback_type}'. Allowed: {sorted(allowed)}")

    with db_session(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO user_feedback (article_id, feedback_type, notes, created_at)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            """,
            (article_id, clean_type, notes.strip()),
        )
        return int(cur.lastrowid)
