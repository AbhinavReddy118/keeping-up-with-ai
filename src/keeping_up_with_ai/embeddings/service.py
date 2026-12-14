"""
Embedding service with SQLite persistent caching and input-fingerprint invalidation.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any, Optional

import numpy as np

from keeping_up_with_ai.database.connection import db_session
from keeping_up_with_ai.embeddings.preprocessing import INPUT_PREP_VERSION, prepare_embedding_input
from keeping_up_with_ai.embeddings.provider import EmbeddingProvider, get_embedding_provider
from keeping_up_with_ai.embeddings.similarity import deserialize_vector, serialize_vector, validate_vector

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Generates, validates, and persistently caches article embeddings."""

    def __init__(
        self,
        provider: Optional[EmbeddingProvider] = None,
        *,
        db_path: str | Path | None = None,
        batch_size: int = 16,
    ):
        self.provider = provider or get_embedding_provider()
        self.db_path = db_path
        self.batch_size = max(1, int(batch_size))

    def get_or_create_embedding(
        self,
        article: dict[str, Any],
        *,
        conn: Optional[sqlite3.Connection] = None,
    ) -> tuple[np.ndarray, bool]:
        """
        Return `(vector, cache_hit)` for a single article.
        Reuses cached vector when `(article_id, model_name, model_revision, input_prep_version, input_fingerprint)`
        matches; otherwise generates and caches outside long write transactions.
        """
        aid = int(article["id"])
        text, input_fp = prepare_embedding_input(article, prefix=self.provider.input_prefix)

        def _lookup(c: sqlite3.Connection) -> Optional[np.ndarray]:
            row = c.execute(
                """
                SELECT vector_blob, embedding_dim, input_fingerprint
                FROM article_embeddings
                WHERE article_id = ?
                  AND model_name = ?
                  AND model_revision = ?
                  AND input_prep_version = ?
                """,
                (aid, self.provider.model_name, self.provider.model_revision, INPUT_PREP_VERSION),
            ).fetchone()
            if not row or row["input_fingerprint"] != input_fp:
                return None
            return deserialize_vector(row["vector_blob"], expected_dim=int(row["embedding_dim"]))

        if conn is not None:
            cached = _lookup(conn)
        else:
            with db_session(self.db_path, readonly=True) as ro_conn:
                cached = _lookup(ro_conn)

        if cached is not None:
            return cached, True

        mat = self.provider.embed_texts([text])
        vec = validate_vector(mat[0], expected_dim=self.provider.dimension)
        blob = serialize_vector(vec)

        upsert_sql = """
            INSERT INTO article_embeddings (
                article_id, model_name, model_revision, input_prep_version,
                input_fingerprint, embedding_dim, vector_blob, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            ON CONFLICT(article_id, model_name, model_revision, input_prep_version) DO UPDATE SET
                input_fingerprint = excluded.input_fingerprint,
                embedding_dim = excluded.embedding_dim,
                vector_blob = excluded.vector_blob,
                updated_at = CURRENT_TIMESTAMP
        """
        params = (
            aid,
            self.provider.model_name,
            self.provider.model_revision,
            INPUT_PREP_VERSION,
            input_fp,
            self.provider.dimension,
            blob,
        )
        if conn is not None:
            conn.execute(upsert_sql, params)
        else:
            with db_session(self.db_path) as w_conn:
                w_conn.execute(upsert_sql, params)

        return vec, False

    def embed_batch(self, articles: list[dict[str, Any]]) -> dict[int, np.ndarray]:
        """Batch-embed articles, reusing cache hits and batching cache misses."""
        if not articles:
            return {}

        results: dict[int, np.ndarray] = {}
        misses: list[tuple[int, str, str]] = []

        with db_session(self.db_path, readonly=True) as ro_conn:
            for art in articles:
                aid = int(art["id"])
                text, input_fp = prepare_embedding_input(art, prefix=self.provider.input_prefix)
                row = ro_conn.execute(
                    """
                    SELECT vector_blob, embedding_dim, input_fingerprint
                    FROM article_embeddings
                    WHERE article_id = ? AND model_name = ? AND model_revision = ? AND input_prep_version = ?
                    """,
                    (aid, self.provider.model_name, self.provider.model_revision, INPUT_PREP_VERSION),
                ).fetchone()
                if row and row["input_fingerprint"] == input_fp:
                    results[aid] = deserialize_vector(row["vector_blob"], expected_dim=int(row["embedding_dim"]))
                else:
                    misses.append((aid, text, input_fp))

        for start in range(0, len(misses), self.batch_size):
            chunk = misses[start : start + self.batch_size]
            vecs = self.provider.embed_texts([t for _, t, _ in chunk])
            with db_session(self.db_path) as w_conn:
                for (aid, _, input_fp), vec in zip(chunk, vecs):
                    valid = validate_vector(vec, expected_dim=self.provider.dimension)
                    blob = serialize_vector(valid)
                    w_conn.execute(
                        """
                        INSERT INTO article_embeddings (
                            article_id, model_name, model_revision, input_prep_version,
                            input_fingerprint, embedding_dim, vector_blob, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                        ON CONFLICT(article_id, model_name, model_revision, input_prep_version) DO UPDATE SET
                            input_fingerprint = excluded.input_fingerprint,
                            embedding_dim = excluded.embedding_dim,
                            vector_blob = excluded.vector_blob,
                            updated_at = CURRENT_TIMESTAMP
                        """,
                        (
                            aid,
                            self.provider.model_name,
                            self.provider.model_revision,
                            INPUT_PREP_VERSION,
                            input_fp,
                            self.provider.dimension,
                            blob,
                        ),
                    )
                    results[aid] = valid

        return results
