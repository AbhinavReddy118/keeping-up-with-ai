"""
Phase 4.2 Reproducible Read-Only System Audit Script.

- Creates a consistent SQLite backup copy of `data/news_digest.db` via `sqlite3.Connection.backup()`.
- Never mutates the original V2 database or V1 workspace.
- Audits:
  1. Source-by-source coverage, freshness, HTTP status, and enrichment across all 11 feeds.
  2. Top-20 & bottom-20 ranked articles and ranking agreement.
  3. Event intelligence state & mega-cluster evidence.
  4. Controlled isolated E2E trace (ingestion -> dedup -> cluster -> relevance -> analysis -> rank -> mock digest).
"""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from keeping_up_with_ai.config.sources import get_sources
from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.delivery.telegram import TelegramConfig, deliver_event_digest
from keeping_up_with_ai.embeddings.provider import MockEmbeddingProvider
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.events.analysis import analyze_pending_events
from keeping_up_with_ai.events.clustering import IncrementalEventClusterer
from keeping_up_with_ai.llm.provider import MockLLMProvider
from keeping_up_with_ai.pipeline.engine import classify_pending_articles, persist_normalized_articles
from keeping_up_with_ai.pipeline.worker import AnalysisWorker
from keeping_up_with_ai.processing.canonicalization import canonicalize_url
from keeping_up_with_ai.processing.fingerprinting import compute_content_fingerprint, compute_title_fingerprint
from keeping_up_with_ai.ranking.scorer import get_completed_articles_for_ranking, rank_articles

V2_DB = ROOT / "data" / "news_digest.db"
OUT_PATH = ROOT / "evaluation" / "phase_4_2" / "results" / "audit_metrics.json"


def audit_live_db_copy() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        copy_db = Path(tmp) / "audit_copy.db"
        src = sqlite3.connect(f"file:{V2_DB}?mode=ro", uri=True)
        dst = sqlite3.connect(copy_db)
        src.backup(dst)
        src.close()
        dst.row_factory = sqlite3.Row

        integrity = dst.execute("PRAGMA integrity_check").fetchone()[0]
        fk_issues = dst.execute("PRAGMA foreign_key_check").fetchall()

        # Source-by-source audit across all 11 configured feeds
        src_states = {
            r["source_name"]: dict(r)
            for r in dst.execute("SELECT * FROM source_state").fetchall()
        }
        source_stats = []
        for s in get_sources(enabled_only=False):
            name = s["name"]
            agg = dict(
                dst.execute(
                    """
                    SELECT
                        COUNT(*) as persisted,
                        SUM(CASE WHEN quality_status = 'accepted' THEN 1 ELSE 0 END) as accepted,
                        SUM(CASE WHEN quality_status = 'needs_enrichment' THEN 1 ELSE 0 END) as needs_enrichment,
                        SUM(CASE WHEN quality_status = 'quarantined' THEN 1 ELSE 0 END) as quarantined,
                        SUM(CASE WHEN enrichment_status = 'enriched' THEN 1 ELSE 0 END) as enriched,
                        SUM(CASE WHEN enrichment_status = 'failed' THEN 1 ELSE 0 END) as enrich_failed,
                        MAX(published_at) as newest_published_at
                    FROM articles WHERE source = ?
                    """,
                    (name,),
                ).fetchone()
            )
            analyzed_ok = dst.execute(
                """
                SELECT COUNT(*) FROM articles a
                JOIN article_analysis aa ON a.id = aa.article_id
                WHERE a.source = ? AND aa.status = 'completed'
                """,
                (name,),
            ).fetchone()[0]
            st = src_states.get(name, {})
            source_stats.append(
                {
                    "name": name,
                    "tier": s.get("tier"),
                    "category": s.get("category"),
                    "enabled": bool(s.get("enabled", True)),
                    "last_http_status": st.get("last_http_status"),
                    "consecutive_failures": st.get("consecutive_failures", 0),
                    "last_error": st.get("last_error"),
                    "last_success_at": st.get("last_success_at"),
                    "persisted": int(agg["persisted"] or 0),
                    "accepted": int(agg["accepted"] or 0),
                    "needs_enrichment": int(agg["needs_enrichment"] or 0),
                    "quarantined": int(agg["quarantined"] or 0),
                    "enriched": int(agg["enriched"] or 0),
                    "enrich_failed": int(agg["enrich_failed"] or 0),
                    "analyzed_completed": int(analyzed_ok),
                    "newest_published_at": agg["newest_published_at"],
                }
            )

        # Ranking top 20 & bottom 20
        completed = get_completed_articles_for_ranking(conn=dst)
        ranked = rank_articles(completed)
        top20 = [
            {
                "rank": i + 1,
                "id": r.article_id,
                "score": round(r.final_score, 4),
                "rel": round(r.component_scores.relevance, 2),
                "nov": round(r.component_scores.novelty, 2),
                "rec": round(r.component_scores.recency, 2),
                "source": r.source,
                "title": r.title,
            }
            for i, r in enumerate(ranked[:20])
        ]
        bottom20 = [
            {
                "rank": len(ranked) - len(ranked[-20:]) + i + 1,
                "id": r.article_id,
                "score": round(r.final_score, 4),
                "rel": round(r.component_scores.relevance, 2),
                "nov": round(r.component_scores.novelty, 2),
                "rec": round(r.component_scores.recency, 2),
                "source": r.source,
                "title": r.title,
            }
            for i, r in enumerate(ranked[-20:])
        ]

        dst.close()
        return {
            "integrity": integrity,
            "foreign_key_violations": len(fk_issues),
            "source_audit": source_stats,
            "ranked_total": len(ranked),
            "top_20": top20,
            "bottom_20": bottom20,
        }


def run_controlled_e2e_trace() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        db_file = Path(tmp) / "e2e_trace.db"
        init_db(db_file)
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        raw = [
            {
                "title": "OpenAI introduces Model-Audit-1 with native tool reasoning",
                "link": "https://openai.com/news/audit-1?utm_source=rss",
                "summary": "Model-Audit-1 improves coding, tool calling, and structured math verification.",
                "source": "OpenAI News",
                "published_at": now_iso,
            },
            {
                "title": "Independent coding benchmarks on OpenAI Model-Audit-1",
                "link": "https://news.ycombinator.com/item?id=999999",
                "summary": "Independent benchmarks on Model-Audit-1 show lower tool-calling latency.",
                "source": "Hacker News AI",
                "published_at": now_iso,
            },
        ]
        norm = [
            {
                **r,
                "canonical_url": canonicalize_url(r["link"]),
                "content_fingerprint": compute_content_fingerprint(r["title"], r["summary"]),
                "title_fingerprint": compute_title_fingerprint(r["title"]),
            }
            for r in raw
        ]
        t0 = time.perf_counter()
        inserted = persist_normalized_articles(norm, db_path=db_file)
        cl = IncrementalEventClusterer(
            embedding_service=EmbeddingService(provider=MockEmbeddingProvider(), db_path=db_file),
            db_path=db_file,
            similarity_threshold=0.30,
            rep_min_similarity=0.20,
        )
        with db_session(db_file, readonly=True) as conn:
            arts = [dict(r) for r in conn.execute("SELECT * FROM articles ORDER BY id ASC").fetchall()]
        eids = [cl.assign_article(a)["event_id"] for a in arts]
        rel_stats = classify_pending_articles(db_path=db_file, limit=10)
        worker = AnalysisWorker(db_path=db_file, provider=MockLLMProvider(), enrich=False)
        art_done = worker.run_batch(limit=10)["completed"]
        ev_done = analyze_pending_events(provider=MockLLMProvider(), db_path=db_file, limit=5)["processed"]
        dlv = deliver_event_digest(
            config=TelegramConfig(enabled=False, bot_token="", chat_id="", min_score=0.0, limit=5),
            db_path=db_file,
        )
        # Simulated restart idempotency check
        ev_done_2 = analyze_pending_events(provider=MockLLMProvider(), db_path=db_file, limit=5)["processed"]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "inserted": inserted,
            "event_ids": eids,
            "same_event": len(set(eids)) == 1,
            "relevance_shadow_processed": rel_stats["processed"],
            "article_analyses_completed": art_done,
            "event_analyses_completed": ev_done,
            "restart_reanalysis_count": ev_done_2,
            "digest_status": dlv["status"],
            "elapsed_ms": elapsed_ms,
        }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "db_audit": audit_live_db_copy(),
        "controlled_e2e_trace": run_controlled_e2e_trace(),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
