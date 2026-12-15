"""
Phase 4.1 Task G: Bounded live local Ollama (`qwen3:4b`) event-level evaluation
on 6 representative events (including single-source, multi-source, incomplete summary,
different timestamps, cache reuse, and post-update evidence invalidation).
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.embeddings.provider import MockEmbeddingProvider
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.events.analysis import analyze_event, analyze_pending_events
from keeping_up_with_ai.events.clustering import IncrementalEventClusterer
from keeping_up_with_ai.llm.provider import OllamaProvider
from keeping_up_with_ai.pipeline.engine import persist_normalized_articles

OUT_PATH = ROOT / "evaluation" / "phase_4_1" / "results" / "event_qwen3_eval.json"


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    provider = OllamaProvider(model="qwen3:4b", base_url="http://localhost:11434", timeout=120.0)

    with tempfile.TemporaryDirectory() as tmp:
        db_file = Path(tmp) / "p41_eval.db"
        init_db(db_file)

        # 8 articles across 5 initial events (multi-source, single-source, incomplete summary, different times)
        articles = [
            {
                "title": "OpenAI introduces Frontier-X reasoning model with 256k context",
                "link": "https://openai.com/fx",
                "summary": "Frontier-X improves coding, tool execution, and math verification across API tiers.",
                "source": "OpenAI News",
                "published_at": "2026-12-14T08:00:00Z",
                "canonical_url": "https://openai.com/fx",
                "content_fingerprint": "fp1",
                "title_fingerprint": "tfp1",
            },
            {
                "title": "Independent coding benchmarks on OpenAI Frontier-X reasoning model",
                "link": "https://hn.example.com/fx",
                "summary": "Frontier-X achieves strong SWE-bench scores with lower tool-calling latency.",
                "source": "Hacker News AI",
                "published_at": "2026-12-14T11:30:00Z",
                "canonical_url": "https://hn.example.com/fx",
                "content_fingerprint": "fp2",
                "title_fingerprint": "tfp2",
            },
            {
                "title": "vLLM v0.9.5 cuts KV-cache fragmentation by 35% with prefix caching",
                "link": "https://github.com/vllm/095",
                "summary": "Release adds chunked prefill, FP8 kernels, and multi-LoRA serving improvements.",
                "source": "GitHub AI Releases",
                "published_at": "2026-12-14T09:00:00Z",
                "canonical_url": "https://github.com/vllm/095",
                "content_fingerprint": "fp3",
                "title_fingerprint": "tfp3",
            },
            {
                "title": "Patch release v5.27.1",
                "link": "https://hf.example.com/p5271",
                "summary": "",  # incomplete RSS summary
                "source": "Hugging Face Transformers Releases",
                "published_at": "2026-12-14T10:00:00Z",
                "canonical_url": "https://hf.example.com/p5271",
                "content_fingerprint": "fp4",
                "title_fingerprint": "tfp4",
            },
            {
                "title": "Direct Preference Optimization stability analysis without reference collapse",
                "link": "https://arxiv.org/abs/2612.99999",
                "summary": "Theoretical and empirical study of KL regularization and length bias in DPO.",
                "source": "arXiv CS.AI",
                "published_at": "2026-12-14T07:00:00Z",
                "canonical_url": "https://arxiv.org/abs/2612.99999",
                "content_fingerprint": "fp5",
                "title_fingerprint": "tfp5",
            },
            {
                "title": "NIST publishes updated AI risk management profile for generative agents",
                "link": "https://techreview.example.com/nist",
                "summary": "Guidance covers provenance tracking, red-teaming docs, and incident reporting.",
                "source": "MIT Tech Review AI",
                "published_at": "2026-12-14T12:00:00Z",
                "canonical_url": "https://techreview.example.com/nist",
                "content_fingerprint": "fp6",
                "title_fingerprint": "tfp6",
            },
        ]
        persist_normalized_articles(articles, db_path=db_file)
        with db_session(db_file, readonly=True) as conn:
            stored = [dict(r) for r in conn.execute("SELECT * FROM articles ORDER BY id ASC").fetchall()]

        cl = IncrementalEventClusterer(
            embedding_service=EmbeddingService(provider=MockEmbeddingProvider(), db_path=db_file),
            db_path=db_file,
            similarity_threshold=0.28,
            rep_min_similarity=0.18,
        )
        eids = []
        for a in stored:
            res = cl.assign_article(a)
            if res["event_id"] not in eids:
                eids.append(res["event_id"])

        latencies: list[float] = []
        passed = 0
        failed = 0
        for eid in eids:
            t0 = time.perf_counter()
            r = analyze_event(eid, provider=provider, db_path=db_file)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            if r and r.get("status") == "completed":
                passed += 1
            else:
                failed += 1

        # Verify cache hit on unchanged event
        cache_check = analyze_event(eids[0], provider=provider, db_path=db_file)

        # Add a new supporting article to event 1 -> triggers STALE -> reanalysis
        persist_normalized_articles(
            [
                {
                    "title": "Enterprise adoption report on OpenAI Frontier-X reasoning model",
                    "link": "https://tc.example.com/fx",
                    "summary": "Case study highlights Frontier-X tool execution and math verification gains.",
                    "source": "TechCrunch AI",
                    "published_at": "2026-12-14T14:00:00Z",
                    "canonical_url": "https://tc.example.com/fx",
                    "content_fingerprint": "fp7",
                    "title_fingerprint": "tfp7",
                }
            ],
            db_path=db_file,
        )
        with db_session(db_file, readonly=True) as conn:
            new_art = dict(conn.execute("SELECT * FROM articles ORDER BY id DESC LIMIT 1").fetchone())
        join_res = cl.assign_article(new_art)
        with db_session(db_file, readonly=True) as conn:
            stale_row = conn.execute(
                "SELECT stage, status FROM event_analysis WHERE event_id = ?",
                (join_res["event_id"],),
            ).fetchone()
        re_res = analyze_pending_events(provider=provider, db_path=db_file, limit=5)

        report = {
            "model": "qwen3:4b",
            "initial_articles": len(articles),
            "clustered_events": len(eids),
            "observed_llm_call_reduction": round(1.0 - (len(eids) / len(articles)), 4),
            "schema_valid_passed": passed,
            "failed": failed,
            "schema_compliance_rate": round(passed / max(1, len(eids)), 4),
            "median_latency_ms": round(float(np.median(latencies)), 1) if latencies else 0.0,
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else 0.0,
            "unchanged_cache_hit": bool(cache_check and cache_check.get("cache_hit")),
            "post_join_stage_before_reanalysis": stale_row["stage"] if stale_row else None,
            "reanalysis_processed": re_res["processed"],
        }
        OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
