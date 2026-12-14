"""Unit tests for Phase 3B text preprocessing, classifiers, calibration, importance, and policy."""

from __future__ import annotations

import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from keeping_up_with_ai.relevance.calibration import (
    classify_confidence_region,
    compute_brier_score,
    compute_ece,
)
from keeping_up_with_ai.relevance.classifier import (
    MockRelevanceClassifier,
    RelevancePrediction,
    SklearnRelevanceClassifier,
)
from keeping_up_with_ai.relevance.features import build_tfidf_feature_union
from keeping_up_with_ai.relevance.importance import score_article_importance
from keeping_up_with_ai.relevance.policy import (
    DECISION_ANALYZE_HIGH_PRIORITY,
    DECISION_ANALYZE_STANDARD,
    DECISION_REVIEW_UNCERTAIN,
    DECISION_SKIP_LOW_RELEVANCE,
    decide_selective_inference,
)
from keeping_up_with_ai.relevance.preprocessing import build_relevance_input, clean_text


def test_preprocessing_preserves_technical_identifiers_and_strips_html():
    raw = "<p>Release <b>v0.8.2</b> for Qwen3-32B adds FP8 &amp; GGUF https://example.com/a</p>"
    cleaned = clean_text(raw)
    assert "v0.8.2" in cleaned
    assert "Qwen3-32B" in cleaned
    assert "FP8" in cleaned
    assert "<p>" not in cleaned
    assert "https://" not in cleaned

    text_empty, fp_empty = build_relevance_input({"title": None, "summary": None})
    assert text_empty == ""
    assert len(fp_empty) == 64


def test_sklearn_classifier_save_load_and_tamper_detection(tmp_path):
    samples = [
        {"title": "Qwen3-32B open weights released under Apache 2.0", "summary": "GGUF quantized open weights checkpoints."},
        {"title": "vLLM v0.8.2 prefix caching open weights benchmark", "summary": "FP8 kernels and quantized weights."},
        {"title": "Register now for free webinar on real estate prompts", "summary": "Marketing funnel free webinar PDF."},
        {"title": "Linux kernel v6.12 free webinar on Wi-Fi driver support", "summary": "Subsystem patch marketing funnel."},
    ]
    labels = [1, 1, 0, 0]
    pipe = Pipeline(
        [
            ("features", build_tfidf_feature_union(include_char_ngrams=False)),
            ("clf", LogisticRegression(max_iter=200, random_state=42)),
        ]
    )
    pipe.fit(samples, labels)
    clf = SklearnRelevanceClassifier(pipe, model_id="test-lr", model_version="1.0.0")
    art_dir = clf.save(tmp_path / "model")

    loaded = SklearnRelevanceClassifier.load(art_dir)
    pred = loaded.predict_article(samples[0])
    assert pred.predicted_label == "RELEVANT"
    assert 0.0 <= pred.relevance_score <= 1.0

    # Tamper with model.joblib and verify checksum failure
    (art_dir / "model.joblib").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        SklearnRelevanceClassifier.load(art_dir)


def test_calibration_metrics_and_regions():
    brier = compute_brier_score([1, 0], [0.9, 0.1])
    assert brier == pytest.approx(0.01)
    ece = compute_ece([1, 0], [0.9, 0.1], n_bins=5)
    assert ece == pytest.approx(0.1)

    assert classify_confidence_region(0.80) == "CONFIDENTLY_RELEVANT"
    assert classify_confidence_region(0.40) == "UNCERTAIN"
    assert classify_confidence_region(0.10) == "CONFIDENTLY_LOW_RELEVANCE"


def test_importance_scoring_and_selective_policy():
    high_art = {
        "title": "OpenAI introduces Frontier-X open weights under Apache 2.0",
        "summary": "Includes FlashAttention benchmarks and system card.",
        "source": "OpenAI News",
        "published_at": "2026-12-13T10:00:00Z",
    }
    promo_art = {
        "title": "Register now for our free webinar on real estate prompts",
        "summary": "Limited seats! Download free PDF.",
        "source": "TechCrunch AI",
    }
    imp_high = score_article_importance(high_art, event_source_count=3)
    imp_promo = score_article_importance(promo_art, event_source_count=1)
    assert imp_high.importance_label == "HIGH"
    assert imp_high.importance_score > imp_promo.importance_score
    assert "promotional_or_fluff_penalty" in imp_promo.reason_codes

    # Shadow mode must never suppress even low-relevance predictions
    low_pred = RelevancePrediction("IRRELEVANT", 0.05, 0.90, 0.05, "m", "1.0", "fp")
    dec_shadow = decide_selective_inference(low_pred, imp_promo, shadow_mode=True)
    assert dec_shadow.proposed_decision == DECISION_SKIP_LOW_RELEVANCE
    assert dec_shadow.applied_decision == DECISION_ANALYZE_STANDARD
    assert dec_shadow.should_analyze is True

    # Active mode skips confident low-relevance + low-importance, but protects uncertain & fallback
    dec_active = decide_selective_inference(low_pred, imp_promo, shadow_mode=False)
    assert dec_active.applied_decision == DECISION_SKIP_LOW_RELEVANCE
    assert dec_active.should_analyze is False

    unc_pred = RelevancePrediction("IRRELEVANT", 0.40, 0.20, 0.40, "m", "1.0", "fp")
    dec_unc = decide_selective_inference(unc_pred, imp_promo, shadow_mode=False)
    assert dec_unc.applied_decision == DECISION_REVIEW_UNCERTAIN
    assert dec_unc.should_analyze is True

    dec_fallback = decide_selective_inference(None, imp_promo, shadow_mode=False)
    assert dec_fallback.applied_decision == DECISION_ANALYZE_STANDARD
    assert dec_fallback.should_analyze is True

    high_pred = RelevancePrediction("RELEVANT", 0.92, 0.84, 0.92, "m", "1.0", "fp")
    dec_high = decide_selective_inference(high_pred, imp_high, shadow_mode=True)
    assert dec_high.applied_decision == DECISION_ANALYZE_HIGH_PRIORITY
