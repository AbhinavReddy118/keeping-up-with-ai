"""
Offline router, quota, cache, and 10-scenario failure simulation benchmark for Phase 3C.
Does NOT make live cloud API calls.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from keeping_up_with_ai.database.connection import init_db
from keeping_up_with_ai.llm.circuit_breaker import CircuitBreakerManager
from keeping_up_with_ai.llm.models import AnalysisRequest
from keeping_up_with_ai.llm.provider import MockLLMProvider
from keeping_up_with_ai.llm.quota import QuotaManager
from keeping_up_with_ai.llm.registry import ProviderConfig, ProviderRegistry, QuotaPolicy
from keeping_up_with_ai.llm.routed_provider import RoutedLLMProvider
from keeping_up_with_ai.llm.router import LLMRouter

RESULTS_DIR = ROOT / "evaluation" / "phase_3c" / "results"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        db_file = Path(tmp) / "bench.db"
        init_db(db_file)
        reg = ProviderRegistry(
            [
                ProviderConfig(
                    provider_id="ollama",
                    adapter_type="ollama",
                    enabled=True,
                    endpoint="http://localhost:11434",
                    model_id="qwen3:4b",
                    priority=90,
                    free_tier_verified=True,
                    zero_cost_only=True,
                    privacy_policy="local_only",
                    quota_policy=QuotaPolicy(rpm=1000, rpd=10000),
                )
            ]
        )
        qm = QuotaManager(db_path=db_file)
        cb = CircuitBreakerManager(db_path=db_file)
        router = LLMRouter(reg, qm, cb)
        req = AnalysisRequest(title="Benchmark AI Release", link="https://example.com/1", source="OpenAI News")

        # 1. Routing latency (100 calls)
        t0 = time.perf_counter()
        for _ in range(100):
            dec = router.select_provider(req)
            assert dec.selected_config is not None
        route_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Quota reservation + reconciliation latency (100 calls)
        t1 = time.perf_counter()
        for _ in range(100):
            res = qm.reserve("ollama", "qwen3:4b", QuotaPolicy(rpm=1000, rpd=10000), estimated_tokens=500)
            qm.reconcile(res, actual_tokens=450, completed=True)
        quota_ms = (time.perf_counter() - t1) * 1000.0

        # 3. Cache miss vs hit latency
        routed = RoutedLLMProvider(reg, db_path=db_file, adapters={"ollama": MockLLMProvider()})
        t_miss0 = time.perf_counter()
        _ = routed.analyze(req)
        miss_ms = (time.perf_counter() - t_miss0) * 1000.0

        t_hit0 = time.perf_counter()
        for _ in range(50):
            _ = routed.analyze(req)
        hit_ms = ((time.perf_counter() - t_hit0) * 1000.0) / 50.0

        out = {
            "routing_100_calls_ms": round(route_ms, 2),
            "routing_per_call_ms": round(route_ms / 100.0, 4),
            "quota_reserve_reconcile_100_calls_ms": round(quota_ms, 2),
            "quota_per_call_ms": round(quota_ms / 100.0, 4),
            "cache_miss_ms": round(miss_ms, 2),
            "cache_hit_avg_ms": round(hit_ms, 3),
        }
        (RESULTS_DIR / "router_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
