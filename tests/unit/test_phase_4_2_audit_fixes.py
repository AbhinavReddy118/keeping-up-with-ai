"""Regression test for Phase 4.2 audit fix: model-aware default clustering thresholds."""

from __future__ import annotations

from keeping_up_with_ai.embeddings.provider import MockEmbeddingProvider
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.events.clustering import IncrementalEventClusterer, default_thresholds_for_model


def test_model_aware_default_clustering_thresholds():
    assert default_thresholds_for_model("BAAI/bge-small-en-v1.5") == (0.80, 0.68)
    assert default_thresholds_for_model("sentence-transformers/all-MiniLM-L6-v2") == (0.62, 0.50)
    assert default_thresholds_for_model("intfloat/e5-small-v2") == (0.76, 0.64)
    assert default_thresholds_for_model("mock-embed-v1") == (0.52, 0.42)

    cl = IncrementalEventClusterer(
        embedding_service=EmbeddingService(provider=MockEmbeddingProvider()),
    )
    assert cl.similarity_threshold == 0.52
    assert cl.rep_min_similarity == 0.42
