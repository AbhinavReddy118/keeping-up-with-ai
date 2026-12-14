"""
SQLite-backed persistent inference cache keyed by evidence fingerprint, task,
prompt version, schema version, provider, and model identity.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from keeping_up_with_ai.database.connection import db_session
from keeping_up_with_ai.llm.models import AnalysisResult


def build_evidence_fingerprint(
    *,
    title: str,
    source: str,
    published_at: Optional[str],
    summary: Optional[str],
) -> str:
    payload = f"{(title or '').strip()}|{(source or '').strip()}|{(published_at or '').strip()}|{(summary or '').strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_cache_key(
    *,
    evidence_fingerprint: str,
    task_id: str,
    prompt_version: str,
    schema_version: str,
    provider_id: str,
    model_id: str,
) -> str:
    raw = f"{evidence_fingerprint}|{task_id}|{prompt_version}|{schema_version}|{provider_id}|{model_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class InferenceCache:
    """Persistent cache for validated LLM analysis results."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = db_path

    def get(self, cache_key: str) -> Optional[AnalysisResult]:
        with db_session(self.db_path, readonly=True) as conn:
            row = conn.execute(
                "SELECT result_json, prompt_version, provider_id, model_id FROM inference_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if not row:
                return None
            data = json.loads(row["result_json"])
            res = AnalysisResult.from_dict(
                data,
                prompt_version=str(row["prompt_version"]),
                raw_response=row["result_json"],
            )
            res.provider_id = str(row["provider_id"])
            res.model_id = str(row["model_id"])
            return res

    def put(
        self,
        *,
        cache_key: str,
        article_id: Optional[int],
        evidence_fingerprint: str,
        task_id: str,
        prompt_version: str,
        schema_version: str,
        provider_id: str,
        model_id: str,
        result: AnalysisResult,
    ) -> None:
        payload: dict[str, Any] = {
            "relevance_score": result.relevance_score,
            "summary": result.summary,
            "key_points": result.key_points,
            "topics": result.topics,
            "technologies": result.technologies,
            "companies": result.companies,
            "people": result.people,
            "models": result.models,
            "event_type": result.event_type,
            "novelty": result.novelty,
            "confidence": result.confidence,
        }
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO inference_cache (
                    cache_key, article_id, evidence_fingerprint, task_id,
                    prompt_version, schema_version, provider_id, model_id, result_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                ON CONFLICT(cache_key) DO UPDATE SET
                    result_json = excluded.result_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    cache_key,
                    article_id,
                    evidence_fingerprint,
                    task_id,
                    prompt_version,
                    schema_version,
                    provider_id,
                    model_id,
                    json.dumps(payload),
                ),
            )
