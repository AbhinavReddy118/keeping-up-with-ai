"""
Embedding provider abstractions: Mock (offline tests), TF-IDF (lightweight CPU baseline),
and Transformers (lazy-loaded local neural encoder).
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from keeping_up_with_ai.embeddings.similarity import l2_normalize, validate_vector

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-\.]+")


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails."""


class EmbeddingProvider(ABC):
    """Abstract base class for local embedding providers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        pass

    @property
    @abstractmethod
    def model_revision(self) -> str:
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        pass

    @property
    def input_prefix(self) -> str:
        return ""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return `(len(texts), dimension)` L2-normalized float32 matrix."""
        pass


class MockEmbeddingProvider(EmbeddingProvider):
    """
    Deterministic, zero-dependency offline embedding provider for tests.
    Hashes word tokens into a fixed 384-dim unit vector so lexically related
    texts produce higher cosine similarity than unrelated texts.
    """

    def __init__(self, dim: int = 384, model_name: str = "mock-embed-v1", model_revision: str = "1.0"):
        self._dim = dim
        self._model_name = model_name
        self._model_revision = model_revision

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model_revision(self) -> str:
        return self._model_revision

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)

        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = _TOKEN_RE.findall((text or "").lower())
            if not tokens:
                out[row_idx, 0] = 1.0
                continue
            vec = np.zeros(self._dim, dtype=np.float32)
            for tok in tokens:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self._dim
                sign = 1.0 if (digest[4] % 2 == 0) else -1.0
                vec[bucket] += sign
            # Fallback if hash collisions cancelled out
            if float(np.linalg.norm(vec)) <= 1e-12:
                vec[0] = 1.0
            out[row_idx] = l2_normalize(vec)
        return out


class TfidfEmbeddingProvider(EmbeddingProvider):
    """
    Lightweight non-neural TF-IDF + feature-hashing baseline using scikit-learn.
    Deterministic across restarts without requiring corpus refitting (HashingVectorizer + L2).
    """

    def __init__(self, dim: int = 384):
        self._dim = dim
        self._vectorizer = None

    @property
    def model_name(self) -> str:
        return "sklearn-hashing-tfidf"

    @property
    def model_revision(self) -> str:
        return "1.0"

    @property
    def dimension(self) -> int:
        return self._dim

    def _get_vectorizer(self):
        if self._vectorizer is None:
            from sklearn.feature_extraction.text import HashingVectorizer

            self._vectorizer = HashingVectorizer(
                n_features=self._dim,
                ngram_range=(1, 2),
                alternate_sign=True,
                norm="l2",
                dtype=np.float32,
            )
        return self._vectorizer

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        vec = self._get_vectorizer()
        mat = vec.transform([t or "" for t in texts]).toarray().astype(np.float32)
        for i in range(len(mat)):
            if float(np.linalg.norm(mat[i])) <= 1e-12:
                mat[i, 0] = 1.0
            mat[i] = l2_normalize(mat[i])
        return mat


class TransformersEmbeddingProvider(EmbeddingProvider):
    """
    Lazy-loaded local Hugging Face Transformers encoder running on CPU.
    Defaults to `local_files_only=True` so normal app startup never downloads weights.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        model_revision: str = "main",
        dimension: int = 384,
        local_files_only: bool = True,
        max_length: int = 256,
    ):
        self._model_name = model_name
        self._model_revision = model_revision
        self._dimension = dimension
        self._local_files_only = local_files_only
        self._max_length = max_length
        self._tokenizer = None
        self._model = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model_revision(self) -> str:
        return self._model_revision

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def input_prefix(self) -> str:
        if "e5-" in self._model_name.lower():
            return "passage: "
        return ""

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self._model_name,
                revision=self._model_revision,
                local_files_only=self._local_files_only,
                trust_remote_code=False,
            )
            self._model = AutoModel.from_pretrained(
                self._model_name,
                revision=self._model_revision,
                local_files_only=self._local_files_only,
                trust_remote_code=False,
            )
            self._model.to("cpu")
            self._model.eval()
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load local embedding model '{self._model_name}' (local_files_only={self._local_files_only}): {exc}"
            ) from exc

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dimension), dtype=np.float32)
        self._load()
        import torch

        try:
            encoded = self._tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self._max_length,
                return_tensors="pt",
            )
            with torch.inference_mode():
                outputs = self._model(**encoded)
                if "bge-" in self._model_name.lower():
                    # BGE models use CLS token pooling per official model card
                    pooled = outputs.last_hidden_state[:, 0]
                else:
                    mask = encoded["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
                    summed = torch.sum(outputs.last_hidden_state * mask, dim=1)
                    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
                    pooled = summed / counts
                vecs = pooled.cpu().numpy().astype(np.float32)
        except Exception as exc:
            raise EmbeddingError(f"Embedding inference failed: {exc}") from exc

        for i in range(len(vecs)):
            vecs[i] = l2_normalize(validate_vector(vecs[i], expected_dim=self._dimension))
        return vecs


def get_embedding_provider(provider_name: Optional[str] = None) -> EmbeddingProvider:
    """Factory returning the configured embedding provider (`mock` default for tests/dev)."""
    selected = (provider_name or os.getenv("EMBEDDING_PROVIDER", "mock")).strip().lower()
    if selected == "mock":
        return MockEmbeddingProvider()
    if selected == "tfidf":
        return TfidfEmbeddingProvider()
    if selected == "transformers":
        model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        revision = os.getenv("EMBEDDING_REVISION", "main")
        dim = int(os.getenv("EMBEDDING_DIM", "384"))
        local_only = os.getenv("EMBEDDING_LOCAL_ONLY", "true").strip().lower() in {"1", "true", "yes"}
        return TransformersEmbeddingProvider(
            model_name=model_name,
            model_revision=revision,
            dimension=dim,
            local_files_only=local_only,
        )
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: '{selected}'")
