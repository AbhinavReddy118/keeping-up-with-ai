"""Semantic embedding generation, caching, and similarity utilities."""

from keeping_up_with_ai.embeddings.preprocessing import (
    INPUT_PREP_VERSION,
    prepare_embedding_input,
)
from keeping_up_with_ai.embeddings.provider import (
    EmbeddingError,
    EmbeddingProvider,
    MockEmbeddingProvider,
    TfidfEmbeddingProvider,
    TransformersEmbeddingProvider,
    get_embedding_provider,
)
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.embeddings.similarity import (
    batch_cosine_similarities,
    cosine_similarity,
    deserialize_vector,
    serialize_vector,
    validate_vector,
)

__all__ = [
    "EmbeddingError",
    "EmbeddingProvider",
    "EmbeddingService",
    "INPUT_PREP_VERSION",
    "MockEmbeddingProvider",
    "TfidfEmbeddingProvider",
    "TransformersEmbeddingProvider",
    "batch_cosine_similarities",
    "cosine_similarity",
    "deserialize_vector",
    "get_embedding_provider",
    "prepare_embedding_input",
    "serialize_vector",
    "validate_vector",
]
