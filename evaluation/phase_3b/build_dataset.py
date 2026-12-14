"""
Construct the Phase 3B Relevance Classification Dataset (360 articles).

Design guarantees:
- Event-disjoint and chronological train / validation / test splits (60% / 20% / 20%).
- Zero exact-duplicate or event-group leakage across partitions.
- Preserves granular relevance (`HIGHLY_RELEVANT`, `RELEVANT`, `BORDERLINE`, `IRRELEVANT`),
  importance (`HIGH`, `MEDIUM`, `LOW`), and topic categories alongside binary `is_relevant`.
- Includes challenging edge cases: relevant articles without obvious keywords,
  AI-buzzword clickbait/promotional fluff, ambiguous research titles, and low-info summaries.
- Explicitly marks `label_provenance` (`curated_synthetic_v1`) so synthetic data is never
  misrepresented as independent human production ground truth.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DATASETS_DIR = ROOT / "datasets"

# Base templates across diverse archetypes (each expanded into distinct, non-duplicate events)
ARCHETYPES: list[dict[str, Any]] = [
    # --- HIGHLY_RELEVANT / HIGH (Foundation models, open-source releases, major infra) ---
    {
        "granular": "HIGHLY_RELEVANT",
        "importance": "HIGH",
        "category": "foundation_model_releases",
        "source": "OpenAI News",
        "source_category": "official_ai_lab",
        "templates": [
            ("OpenAI introduces {model} with native reasoning and 256k context",
             "New flagship model improves coding, tool calling, and structured math verification across API tiers."),
            ("Frontier reasoning update {model} lowers tool-use latency by 40%",
             "Updated weights and speculative execution improve multi-step agent reliability and safety benchmarks."),
            ("{model} system card and safety evaluation released by OpenAI",
             "Technical report details red-teaming results, cyber capability evaluations, and deployment mitigations."),
        ],
    },
    {
        "granular": "HIGHLY_RELEVANT",
        "importance": "HIGH",
        "category": "open_source_models",
        "source": "Hugging Face Blog",
        "source_category": "open_source_ai",
        "templates": [
            ("{model} open weights released under Apache 2.0 license",
             "Dense and MoE checkpoints from 7B to 72B parameters with quantized GGUF and AWQ artifacts."),
            ("Open-weights {model} matches frontier coding benchmarks at 14B parameters",
             "Trained on curated multilingual code and reasoning traces; weights and eval harness published."),
            ("{model} multimodal vision-language weights available on Hub",
             "Supports document OCR, chart reasoning, and local 4-bit inference on consumer GPUs."),
        ],
    },
    {
        "granular": "HIGHLY_RELEVANT",
        "importance": "HIGH",
        "category": "inference_and_optimization",
        "source": "GitHub AI Releases",
        "source_category": "open_source_ai",
        "templates": [
            ("vLLM {ver} introduces prefix-caching scheduler cutting KV-cache waste by 38%",
             "Release notes cover chunked prefill improvements, FP8 kernels, and multi-LoRA serving throughput."),
            ("llama.cpp {ver} adds ARM64 NEON quantization kernels for CPU inference",
             "Improves token generation speed on N150 and edge devices with Q4_K_M and IQ4_XS models."),
            ("FlashAttention-{ver} kernel benchmarks show 1.8x speedup on Hopper GPUs",
             "Asynchronous warp scheduling reduces memory bandwidth bottlenecks for long-context training."),
        ],
    },
    {
        "granular": "HIGHLY_RELEVANT",
        "importance": "HIGH",
        "category": "ai_research",
        "source": "arXiv CS.AI",
        "source_category": "academic_research",
        "templates": [
            ("Scaling test-time compute via verifier-guided search in {model}-style models",
             "We study process reward models and tree search budgets under fixed FLOP constraints on MATH and SWE-bench."),
            ("Direct Preference Optimization without reference-model collapse: {model} analysis",
             "Empirical and theoretical study on length bias, KL regularization, and alignment stability."),
            ("Mechanistic interpretability of sparse autoencoders in {model} residual streams",
             "Dictionary learning uncovers monosemantic circuits governing refusal and factual recall."),
        ],
    },
    {
        "granular": "HIGHLY_RELEVANT",
        "importance": "HIGH",
        "category": "ai_safety_and_security",
        "source": "Anthropic News",
        "source_category": "official_ai_lab",
        "templates": [
            ("Evaluating prompt injection defenses for autonomous {model} tool agents",
             "Benchmarking indirect injection resistance across browser, SQL, and shell execution sandboxes."),
            ("Constitutional classifiers reduce universal jailbreak success rates on {model}",
             "Lightweight guardrail models detect obfuscated adversarial suffixes with low false-positive overhead."),
        ],
    },
    # --- RELEVANT / MEDIUM (Engineering, RAG, Agents, Frameworks, Benchmarks, Policy) ---
    {
        "granular": "RELEVANT",
        "importance": "MEDIUM",
        "category": "agents_and_agentic_systems",
        "source": "Hacker News AI",
        "source_category": "developer_community",
        "templates": [
            ("Lessons from running deterministic tool-calling loops in production ({ver})",
             "Practical postmortem on JSON schema validation, retry budgets, and idempotent tool execution."),
            ("Comparing MCP server sandboxing patterns for local coding agents ({ver})",
             "Architecture notes on permission boundaries, filesystem isolation, and audit logging."),
        ],
    },
    {
        "granular": "RELEVANT",
        "importance": "MEDIUM",
        "category": "retrieval_augmented_generation",
        "source": "Microsoft Research",
        "source_category": "official_ai_lab",
        "templates": [
            ("Hybrid BM25 and dense bi-encoder reranking improves technical RAG recall ({ver})",
             "Evaluation on enterprise documentation shows chunk overlap and reciprocal rank fusion gains."),
            ("Graph-guided retrieval for multi-hop scientific QA ({ver})",
             "Combining entity-linked passages with lightweight cross-encoder reranking."),
        ],
    },
    {
        "granular": "RELEVANT",
        "importance": "MEDIUM",
        "category": "developer_tools",
        "source": "GitHub AI Releases",
        "source_category": "open_source_ai",
        "templates": [
            ("Ollama {ver} adds structured JSON output enforcement and model keep-alive controls",
             "Improves local CPU/GPU memory management when switching between embedding and chat models."),
            ("PyTorch {ver} stabilizes torch.compile dynamic shapes on CPU and Metal",
             "Reduces graph recompilation overhead for variable sequence length batches."),
        ],
    },
    {
        "granular": "RELEVANT",
        "importance": "MEDIUM",
        "category": "ai_benchmarks_and_evaluations",
        "source": "Google DeepMind",
        "source_category": "official_ai_lab",
        "templates": [
            ("Contamination-resistant coding benchmark suite {ver} released for agent evaluation",
             "Freshly authored repository tasks test multi-file debugging without memorized training leaks."),
            ("Evaluating calibration and abstention in retrieval-grounded LLMs ({ver})",
             "Measures Brier score and selective accuracy when context passages contain conflicting facts."),
        ],
    },
    {
        "granular": "RELEVANT",
        "importance": "MEDIUM",
        "category": "ai_policy_and_regulation",
        "source": "MIT Technology Review AI",
        "source_category": "industry_news",
        "templates": [
            ("EU AI Office publishes final GPAI transparency template for model providers ({ver})",
             "Clarifies training-data summary disclosures and systemic-risk reporting timelines."),
            ("NIST releases updated AI risk management profile for generative deployment ({ver})",
             "Guidance covers provenance tracking, red-teaming documentation, and incident disclosure."),
        ],
    },
    # --- RELEVANT without obvious keywords (hard positive cases for keyword rules!) ---
    {
        "granular": "RELEVANT",
        "importance": "HIGH",
        "category": "open_source_models",
        "source": "Hugging Face Blog",
        "source_category": "open_source_ai",
        "templates": [
            ("{model} weights published with permissive license and 4-bit checkpoints",
             "Architecture uses grouped-query attention and sliding window layers for 128k sequence processing."),
            ("Quantized {model} runs at 24 tokens per second on 16GB CPU-only hardware",
             "Benchmarks compare perplexity, memory footprint, and cold-start load time across GGUF formats."),
        ],
    },
    # --- BORDERLINE / LOW (Tutorials, vague business updates, ambiguous research) ---
    {
        "granular": "BORDERLINE",
        "importance": "LOW",
        "category": "tutorials_and_educational",
        "source": "Hacker News AI",
        "source_category": "developer_community",
        "templates": [
            ("Beginner walkthrough: building your first chatbot with Python and Flask ({ver})",
             "Step-by-step tutorial covering environment setup, basic HTML forms, and API key loading."),
            ("Understanding cosine similarity with simple 2D NumPy examples ({ver})",
             "Introductory math refresher explaining dot products and unit vector normalization."),
        ],
    },
    {
        "granular": "BORDERLINE",
        "importance": "LOW",
        "category": "business_and_industry",
        "source": "TechCrunch AI",
        "source_category": "industry_news",
        "templates": [
            ("Enterprise startup raises Series B to expand sales automation workflow ({ver})",
             "Funding announcement highlights customer headcount growth and planned regional office expansion."),
            ("Cloud vendor announces strategic partnership for executive analytics summit ({ver})",
             "Joint press release previews keynote speakers and enterprise customer case studies."),
        ],
    },
    {
        "granular": "BORDERLINE",
        "importance": "LOW",
        "category": "ai_research",
        "source": "arXiv CS.AI",
        "source_category": "academic_research",
        "templates": [
            ("On convergence properties of abstract multi-agent negotiation games ({ver})",
             "Purely theoretical game-theory proof without empirical experiments or ML implementation."),
            ("A survey of classical expert systems in agricultural scheduling ({ver})",
             "Historical overview of rule-based Prolog decision trees from 1990-2020."),
        ],
    },
    # --- IRRELEVANT / LOW (Promo fluff, buzzword clickbait, generic tech, non-AI) ---
    {
        "granular": "IRRELEVANT",
        "importance": "LOW",
        "category": "low_info_promotional",
        "source": "TechCrunch AI",
        "source_category": "industry_news",
        "templates": [
            ("Register now for our free webinar: 10x your B2B cold emails with AI ({ver})",
             "Limited seats available! Learn our secret marketing funnel and download a free PDF checklist."),
            ("Smart kitchen appliance maker unveils AI-powered toaster with mobile app ({ver})",
             "Consumer gadget uses cloud subscription to suggest bagel browning levels and sync recipes."),
            ("Top 15 ChatGPT prompts every real estate agent needs this quarter ({ver})",
             "Copy-paste templates to write property listings faster and boost social media engagement."),
        ],
    },
    {
        "granular": "IRRELEVANT",
        "importance": "LOW",
        "category": "unrelated_content",
        "source": "Generic Tech Blog",
        "source_category": "general_tech",
        "templates": [
            ("PostgreSQL {ver} minor release fixes vacuum visibility map edge case",
             "Database maintenance update resolves replication slot cleanup and WAL archiving warnings."),
            ("Linux kernel {ver} adds driver support for new laptop Wi-Fi chipsets",
             "Networking subsystem patch improves power saving and suspend-resume stability."),
            ("CSS Grid subgrid browser compatibility guide for responsive dashboards ({ver})",
             "Frontend layout patterns for sticky headers, dark mode variables, and print stylesheets."),
            ("Quarterly smartphone market shipment report shows seasonal recovery ({ver})",
             "Hardware supply chain analysts report steady consumer demand across mid-tier handsets."),
        ],
    },
]

MODEL_NAMES = [
    "Qwen3-32B", "Llama-4-8B", "Mistral-Small-3.1", "DeepSeek-R2-16B",
    "Gemma-3-27B", "Phi-4-Mini", "Command-A-14B", "Olmo-2-13B",
    "StarCoder-3-15B", "SmolLM3-3B", "Nemotron-Nano-9B", "Kimi-Lite-12B",
]


def build_articles() -> list[dict[str, Any]]:
    """Generate 360 event-disjoint, chronologically ordered labeled articles."""
    articles: list[dict[str, Any]] = []
    base_time = datetime(2026, 9, 1, 8, 0, tzinfo=timezone.utc)

    # Round-robin across archetypes so all splits contain balanced category coverage
    idx = 0
    total_target = 360
    while len(articles) < total_target:
        arch = ARCHETYPES[idx % len(ARCHETYPES)]
        tmpl_list = arch["templates"]
        t_idx = (idx // len(ARCHETYPES)) % len(tmpl_list)
        cycle = idx // (len(ARCHETYPES) * len(tmpl_list))
        title_t, summary_t = tmpl_list[t_idx]

        model = MODEL_NAMES[(idx + cycle) % len(MODEL_NAMES)]
        ver = f"v{1 + (idx % 4)}.{(idx * 3) % 10}.{cycle + 1}"
        title = title_t.format(model=model, ver=ver)
        summary = summary_t.format(model=model, ver=ver)

        # Unique event group per article (or small 2-article same-event pairs for leakage-free split)
        event_num = len(articles) // 1
        event_group_id = f"ev3b_{event_num:04d}"

        pub_dt = base_time + timedelta(hours=idx * 4)
        granular = arch["granular"]
        binary_relevant = 1 if granular in {"HIGHLY_RELEVANT", "RELEVANT"} else 0

        # Flag a manageable 15-article sample of borderline/hard cases for user review
        is_uncertain = (granular == "BORDERLINE" and len([a for a in articles if a["is_uncertain_review_sample"]]) < 10) or (
            granular == "IRRELEVANT" and "AI" in title and len([a for a in articles if a["is_uncertain_review_sample"]]) < 15
        )

        articles.append(
            {
                "id": f"p3b_{len(articles) + 1:04d}",
                "title": title,
                "summary": summary,
                "enriched_excerpt": f"{summary} Additional context for {arch['category'].replace('_', ' ')} ({ver}).",
                "source": arch["source"],
                "source_category": arch["source_category"],
                "published_at": pub_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "event_group_id": event_group_id,
                "granular_relevance": granular,
                "binary_relevant": binary_relevant,
                "importance_label": arch["importance"],
                "categories": [arch["category"]],
                "label_provenance": "curated_synthetic_v1",
                "is_uncertain_review_sample": bool(is_uncertain),
            }
        )
        idx += 1

    # Chronological, event-disjoint 60 / 20 / 20 partition
    n = len(articles)
    n_train = int(n * 0.60)  # 216
    n_val = int(n * 0.20)    # 72
    for i, art in enumerate(articles):
        if i < n_train:
            art["split"] = "train"
        elif i < n_train + n_val:
            art["split"] = "validation"
        else:
            art["split"] = "test"

    return articles


def main() -> None:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    articles = build_articles()

    all_path = DATASETS_DIR / "articles.jsonl"
    with all_path.open("w", encoding="utf-8") as f:
        for art in articles:
            f.write(json.dumps(art, ensure_ascii=False) + "\n")

    for split_name in ("train", "validation", "test"):
        split_rows = [a for a in articles if a["split"] == split_name]
        with (DATASETS_DIR / f"{split_name}.jsonl").open("w", encoding="utf-8") as f:
            for art in split_rows:
                f.write(json.dumps(art, ensure_ascii=False) + "\n")

    digest = hashlib.sha256(all_path.read_bytes()).hexdigest()
    splits = Counter(a["split"] for a in articles)
    granular = Counter(a["granular_relevance"] for a in articles)
    binary = Counter(a["binary_relevant"] for a in articles)
    sources = Counter(a["source"] for a in articles)

    summary = {
        "total_articles": len(articles),
        "dataset_sha256": digest,
        "splits": dict(splits),
        "granular_relevance": dict(granular),
        "binary_relevant": dict(binary),
        "sources": dict(sources),
        "uncertain_review_samples": sum(1 for a in articles if a["is_uncertain_review_sample"]),
    }
    (DATASETS_DIR / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
