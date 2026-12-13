"""
Scikit-learn compatible NLP & domain-signal feature extraction for relevance classification.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from keeping_up_with_ai.relevance.preprocessing import build_relevance_input

_TECH_ID_RE = re.compile(
    r"\b(?:v\d+\.\d+(?:\.\d+)?|fp8|fp16|int4|int8|gguf|awq|moe|kv[- ]cache|"
    r"flashattention|vllm|llama\.cpp|torch\.compile|apache[- ]2\.0|mit license|"
    r"\d+b parameters?|\d+k context)\b",
    re.IGNORECASE,
)
_PROMO_RE = re.compile(
    r"\b(?:webinar|register now|limited seats|free pdf|cold emails|real estate|"
    r"smart toaster|prompts every|marketing funnel|boost social media)\b",
    re.IGNORECASE,
)
_ARXIV_RE = re.compile(r"\b(?:arxiv|benchmark|ablation|verifier|perplexity|reward model)\b", re.IGNORECASE)


class TextColumnExtractor(BaseEstimator, TransformerMixin):
    """Extract normalized text strings from article dicts inside an sklearn Pipeline."""

    def __init__(self, mode: str = "title_plus_summary"):
        self.mode = mode

    def fit(self, X: Iterable[dict[str, Any]], y: Any = None):
        return self

    def transform(self, X: Iterable[dict[str, Any]]) -> list[str]:
        return [build_relevance_input(item, mode=self.mode)[0] for item in X]


class DomainSignalExtractor(BaseEstimator, TransformerMixin):
    """
    Extract inexpensive, leak-free lexical & structural domain indicators from article dicts.
    Does NOT use source identity as an automatic relevance shortcut.
    """

    def __init__(self, mode: str = "title_plus_summary"):
        self.mode = mode

    def fit(self, X: Iterable[dict[str, Any]], y: Any = None):
        return self

    def transform(self, X: Iterable[dict[str, Any]]) -> np.ndarray:
        rows: list[list[float]] = []
        for item in X:
            text, _ = build_relevance_input(item, mode=self.mode)
            title = str(item.get("title") or "")
            summary = str(item.get("summary") or "")
            tech_hits = float(min(5, len(_TECH_ID_RE.findall(text))))
            promo_hits = float(min(5, len(_PROMO_RE.findall(text))))
            research_hits = float(min(5, len(_ARXIV_RE.findall(text))))
            title_len = min(1.0, len(title) / 120.0)
            summary_len = min(1.0, len(summary) / 300.0)
            has_digits = 1.0 if any(ch.isdigit() for ch in title) else 0.0
            rows.append([tech_hits, promo_hits, research_hits, title_len, summary_len, has_digits])
        return np.asarray(rows, dtype=np.float32)


def build_tfidf_feature_union(
    *,
    mode: str = "title_plus_summary",
    include_char_ngrams: bool = True,
    include_metadata: bool = True,
) -> FeatureUnion:
    """Build an sklearn FeatureUnion combining word TF-IDF, optional char TF-IDF, and domain signals."""
    from sklearn.pipeline import Pipeline

    word_pipe = Pipeline(
        [
            ("text", TextColumnExtractor(mode=mode)),
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=8000,
                    token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-\._]+\b",
                ),
            ),
        ]
    )
    transformers: list[tuple[str, Any]] = [("word_tfidf", word_pipe)]

    if include_char_ngrams:
        char_pipe = Pipeline(
            [
                ("text", TextColumnExtractor(mode=mode)),
                (
                    "char_tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                        min_df=3,
                        max_features=6000,
                    ),
                ),
            ]
        )
        transformers.append(("char_tfidf", char_pipe))

    if include_metadata:
        transformers.append(("domain_signals", DomainSignalExtractor(mode=mode)))

    return FeatureUnion(transformers)
