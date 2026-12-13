"""
Deterministic baselines, lightweight ML classifiers, and verified artifact loading.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import joblib

from keeping_up_with_ai.relevance.preprocessing import build_relevance_input

_AI_KEYWORDS_RE = re.compile(
    r"\b(?:ai|llm|llms|gpt|claude|gemini|llama|qwen|mistral|deepseek|gemma|"
    r"transformer|diffusion|rag|agent|agentic|inference|quantization|benchmark|"
    r"vllm|pytorch|huggingface|arxiv|neural|reasoning|jailbreak|alignment)\b",
    re.IGNORECASE,
)
_PRIMARY_AI_SOURCES = {
    "OpenAI News",
    "Anthropic News",
    "Google DeepMind",
    "Hugging Face Blog",
    "Microsoft Research",
    "arXiv CS.AI",
}


@dataclass(frozen=True)
class RelevancePrediction:
    predicted_label: str  # "RELEVANT" | "IRRELEVANT"
    relevance_score: float  # calibrated probability in [0.0, 1.0]
    confidence: float  # distance-based certainty in [0.0, 1.0]
    raw_score: float
    model_id: str
    model_version: str
    input_fingerprint: str


def predict_keyword_baseline(article: dict[str, Any]) -> int:
    text, _ = build_relevance_input(article, mode="title_plus_summary")
    return 1 if _AI_KEYWORDS_RE.search(text) else 0


def predict_source_baseline(article: dict[str, Any]) -> int:
    return 1 if str(article.get("source") or "").strip() in _PRIMARY_AI_SOURCES else 0


def predict_combined_rule_baseline(article: dict[str, Any]) -> int:
    return 1 if (predict_keyword_baseline(article) or predict_source_baseline(article)) else 0


class MockRelevanceClassifier:
    """Deterministic offline classifier for tests and fallback verification."""

    model_id = "mock-relevance-v1"
    model_version = "1.0.0"

    def predict_article(self, article: dict[str, Any]) -> RelevancePrediction:
        text, fp = build_relevance_input(article, mode="title_plus_summary")
        lower = text.lower()
        promo = any(w in lower for w in ("webinar", "register now", "free pdf", "smart toaster", "real estate"))
        ai_hit = bool(_AI_KEYWORDS_RE.search(text)) or any(
            w in lower for w in ("gguf", "apache 2.0", "weights published", "kv-cache", "flashattention")
        )
        if promo:
            prob = 0.08
        elif ai_hit:
            prob = 0.88
        else:
            prob = 0.22
        label = "RELEVANT" if prob >= 0.5 else "IRRELEVANT"
        confidence = round(abs(prob - 0.5) * 2.0, 4)
        return RelevancePrediction(
            predicted_label=label,
            relevance_score=round(prob, 4),
            confidence=confidence,
            raw_score=round(prob, 4),
            model_id=self.model_id,
            model_version=self.model_version,
            input_fingerprint=fp,
        )


class SklearnRelevanceClassifier:
    """Production lightweight scikit-learn relevance classifier with SHA-256 artifact verification."""

    def __init__(
        self,
        pipeline: Any,
        *,
        model_id: str,
        model_version: str,
        mode: str = "title_plus_summary",
        decision_threshold: float = 0.5,
    ):
        self.pipeline = pipeline
        self.model_id = model_id
        self.model_version = model_version
        self.mode = mode
        self.decision_threshold = float(decision_threshold)

    def predict_proba_batch(self, articles: list[dict[str, Any]]) -> list[float]:
        if not articles:
            return []
        probs = self.pipeline.predict_proba(articles)[:, 1]
        return [float(p) for p in probs]

    def predict_article(self, article: dict[str, Any]) -> RelevancePrediction:
        _, fp = build_relevance_input(article, mode=self.mode)
        prob = self.predict_proba_batch([article])[0]
        label = "RELEVANT" if prob >= self.decision_threshold else "IRRELEVANT"
        confidence = min(1.0, max(0.0, abs(prob - 0.5) * 2.0))
        return RelevancePrediction(
            predicted_label=label,
            relevance_score=round(prob, 4),
            confidence=round(confidence, 4),
            raw_score=round(prob, 4),
            model_id=self.model_id,
            model_version=self.model_version,
            input_fingerprint=fp,
        )

    def save(self, artifact_dir: str | Path, metadata: Optional[dict[str, Any]] = None) -> Path:
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model_path = out_dir / "model.joblib"
        joblib.dump(self.pipeline, model_path, compress=3)
        artifact_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

        manifest = {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "mode": self.mode,
            "decision_threshold": self.decision_threshold,
            "artifact_file": "model.joblib",
            "artifact_sha256": artifact_sha,
        }
        if metadata:
            manifest.update(metadata)
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, artifact_dir: str | Path) -> "SklearnRelevanceClassifier":
        base = Path(artifact_dir)
        manifest_path = base / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing classifier manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_path = base / manifest["artifact_file"]
        if not model_path.exists():
            raise FileNotFoundError(f"Missing classifier artifact: {model_path}")

        actual_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
        expected_sha = manifest.get("artifact_sha256", "")
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError(
                f"Classifier artifact checksum mismatch for {model_path}: expected {expected_sha}, got {actual_sha}"
            )

        pipeline = joblib.load(model_path)
        return cls(
            pipeline=pipeline,
            model_id=str(manifest["model_id"]),
            model_version=str(manifest["model_version"]),
            mode=str(manifest.get("mode", "title_plus_summary")),
            decision_threshold=float(manifest.get("decision_threshold", 0.5)),
        )
