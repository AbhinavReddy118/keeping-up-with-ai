"""
Reproducible generator for the Phase 3A semantic event clustering evaluation dataset.

Splits strictly by `event_id` (chronologically: earlier events in `dev`, later events
in `held_out`) so zero articles from any held-out event leak into development tuning.
"""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
DATASETS_DIR.mkdir(parents=True, exist_ok=True)

# 34 realistic AI events (22 dev, 12 chronological held_out)
# Each event contains 1 to 6 articles across diverse sources and phrasing.
EVENTS_SPEC = [
    # --- DEV SPLIT (2026-10-01 to 2026-11-15) ---
    ("evt_001", "dev", "OpenAI", "GPT-5", "2026-10-01", [
        ("OpenAI News", "OpenAI Announces GPT-5 with Native Tool Reasoning", "OpenAI today introduced GPT-5, featuring unified chain-of-thought reasoning and native API tool execution."),
        ("TechCrunch AI", "OpenAI launches GPT-5, its next-generation reasoning model", "OpenAI has officially rolled out GPT-5 to API developers with improved multi-step coding and math reliability."),
        ("MIT Tech Review AI", "Inside OpenAI's GPT-5 release and what changes for enterprise AI", "OpenAI's newly unveiled GPT-5 model focuses on verified tool use and lower hallucination rates."),
        ("Hacker News AI", "GPT-5 is now available in the OpenAI API", "Developers can now access GPT-5 endpoints with structured JSON outputs and extended context."),
        ("Hugging Face Blog", "Independent SWE-bench Evaluation of OpenAI GPT-5", "We benchmarked the newly released GPT-5 model on SWE-bench Verified and compared token latency."),
    ]),
    ("evt_002", "dev", "OpenAI", "Sora 2", "2026-10-03", [
        ("OpenAI News", "Introducing Sora 2 for High-Fidelity Video Generation", "OpenAI released Sora 2 with 4K storyboard controls and synchronized audio generation."),
        ("TechCrunch AI", "OpenAI unveils Sora 2 with synchronized audio and 4K video", "The new Sora 2 video model from OpenAI adds timeline editing and physics consistency."),
        ("Hacker News AI", "OpenAI Sora 2 technical overview and creator access", "Sora 2 launches for Plus and Pro subscribers with improved temporal coherence."),
    ]),
    ("evt_003", "dev", "Anthropic", "Claude 4.5 Opus", "2026-10-05", [
        ("TechCrunch AI", "Anthropic releases Claude 4.5 Opus for complex software engineering", "Anthropic announced Claude 4.5 Opus with autonomous repository debugging and computer use."),
        ("MIT Tech Review AI", "Anthropic's Claude 4.5 Opus targets long-horizon coding agents", "The new Claude 4.5 Opus model improves multi-file code editing and safety evaluations."),
        ("Hacker News AI", "Claude 4.5 Opus benchmarks and pricing breakdown", "Anthropic's latest Opus release reduces cached prompt costs by 40 percent."),
        ("Hugging Face Blog", "Evaluating Claude 4.5 Opus on Agentic Tool-Use Benchmarks", "Independent evaluation of Claude 4.5 Opus across terminal and browser agent tasks."),
    ]),
    ("evt_004", "dev", "Anthropic", "Claude 4 Haiku", "2026-10-08", [
        ("TechCrunch AI", "Anthropic debuts Claude 4 Haiku for ultra-low-latency inference", "Anthropic launched Claude 4 Haiku, a compact model built for sub-second classification and routing."),
        ("Hacker News AI", "Claude 4 Haiku speed and cost comparison", "Anthropic's fast Haiku tier targets high-volume enterprise extraction workloads."),
    ]),
    ("evt_005", "dev", "Google DeepMind", "Gemini 3 Pro", "2026-10-10", [
        ("Google DeepMind Blog", "Gemini 3 Pro: Advancing Multimodal Reasoning at 2M Context", "Google DeepMind introduced Gemini 3 Pro with native video, audio, and code understanding."),
        ("TechCrunch AI", "Google DeepMind rolls out Gemini 3 Pro to Vertex AI and Gemini API", "Developers can now build with Gemini 3 Pro's 2-million-token context window."),
        ("Google Research Blog", "Architectural Innovations Behind Gemini 3 Pro", "A technical look at sparse mixture-of-experts routing in Gemini 3 Pro."),
        ("MIT Tech Review AI", "Google DeepMind bets on long-context multimodal agents with Gemini 3 Pro", "Gemini 3 Pro aims to unify document, audio, and codebase reasoning in one model."),
    ]),
    ("evt_006", "dev", "Google DeepMind", "AlphaFold 4", "2026-10-12", [
        ("Google DeepMind Blog", "AlphaFold 4 Predicts Dynamic Protein-Ligand Complexes", "Google DeepMind published AlphaFold 4, modeling conformational changes in drug discovery."),
        ("MIT Tech Review AI", "DeepMind's AlphaFold 4 tackles moving protein targets", "Researchers say AlphaFold 4 expands structural biology predictions to flexible binding pockets."),
        ("arXiv CS.AI Papers", "Benchmarking AlphaFold 4 on Multi-State Protein Docking", "Empirical analysis of AlphaFold 4 accuracy across GPCR and kinase ligand complexes."),
    ]),
    ("evt_007", "dev", "Meta", "Llama 4 70B", "2026-10-14", [
        ("Hugging Face Blog", "Llama 4 70B Open Weights Now Available on Hugging Face", "Meta's Llama 4 70B open-weight model arrives with GQA and 128k context support."),
        ("TechCrunch AI", "Meta releases Llama 4 70B open-weight model for developers", "Meta published Llama 4 70B weights under its updated community license."),
        ("Hacker News AI", "Running Llama 4 70B locally with 4-bit quantization", "Community benchmarks show Llama 4 70B running at 28 tok/s on dual consumer GPUs."),
        ("Ollama Releases", "Ollama adds official Llama 4 70B GGUF library support", "Ollama now supports Llama 4 70B quantized weights out of the box."),
    ]),
    ("evt_008", "dev", "Alibaba Qwen", "Qwen 3 4B", "2026-10-16", [
        ("Hugging Face Blog", "Qwen 3 4B: Compact Reasoning Model for Edge and Laptop CPUs", "Alibaba released Qwen 3 4B under Apache 2.0 with toggleable thinking mode."),
        ("Ollama Releases", "Ollama 0.8.2 ships native Qwen 3 4B support", "Users can pull qwen3:4b in Ollama with improved JSON mode and fast CPU inference."),
        ("Hacker News AI", "Qwen 3 4B punches above its weight on local benchmarks", "Developers report strong structured extraction quality from Qwen 3 4B at 2.5 GB RAM."),
    ]),
    ("evt_009", "dev", "Hugging Face", "Transformers v5.0", "2026-10-18", [
        ("Hugging Face Transformers Releases", "Transformers v5.0.0: Unified Attention Backends and Quantization", "Transformers v5.0 introduces a unified FlashAttention-3 interface and native FP8 config."),
        ("Hugging Face Blog", "What's New in Hugging Face Transformers v5.0", "A migration guide to Transformers v5.0's streamlined model loading and KV-cache APIs."),
    ]),
    ("evt_010", "dev", "Microsoft Research", "BitNet 1.58-bit", "2026-10-20", [
        ("Microsoft Research", "BitNet b1.58 Reloaded: Ternary LLM Inference on Standard CPUs", "Microsoft Research open-sourced a ternary 1.58-bit CPU kernel achieving 3x energy savings."),
        ("Hacker News AI", "Microsoft BitNet 1.58-bit CPU inference engine released", "The open-source bitnet.cpp runtime runs 7B ternary models on laptop CPUs."),
        ("TechCrunch AI", "Microsoft Research open-sources fast CPU engine for 1.58-bit AI models", "Microsoft's BitNet project targets low-cost edge deployment without GPUs."),
    ]),
    ("evt_011", "dev", "EU Regulation", "EU AI Act Enforcement", "2026-10-22", [
        ("MIT Tech Review AI", "EU AI Act Transparency Rules Take Effect for Foundation Models", "European regulators begin enforcing training-data summary and systemic-risk reporting rules."),
        ("TechCrunch AI", "Europe's AI Act compliance deadline arrives for general-purpose AI", "AI labs must now publish copyright compliance policies and safety evaluations in the EU."),
    ]),
    ("evt_012", "dev", "arXiv Speculative", "Speculative Decoding Survey", "2026-10-24", [
        ("arXiv CS.AI Papers", "Tree-Structured Speculative Decoding for Batched LLM Serving", "We propose adaptive draft-tree verification achieving 2.4x speedup on vLLM."),
    ]),
    ("evt_013", "dev", "arXiv RAG", "GraphRAG Retrieval", "2026-10-25", [
        ("arXiv CS.AI Papers", "Hierarchical Community Summarization for Multi-Hop GraphRAG", "A study on entity-graph indexing for multi-document question answering."),
    ]),
    ("evt_014", "dev", "arXiv Safety", "Model Unlearning", "2026-10-26", [
        ("arXiv CS.AI Papers", "Gradient-Bounded Machine Unlearning Against Relearning Attacks", "We evaluate weight-perturbation defenses for removing hazardous knowledge from LLMs."),
    ]),
    ("evt_015", "dev", "Ollama", "Ollama 0.8.5", "2026-10-28", [
        ("Ollama Releases", "Ollama v0.8.5: Flash Attention Enabled by Default on Linux", "Ollama 0.8.5 reduces KV-cache memory by 35% on x86-64 and ARM64 servers."),
        ("Hacker News AI", "Ollama 0.8.5 lowers RAM usage for local models", "New release enables Flash Attention and quantized KV cache for home servers."),
    ]),
    ("evt_016", "dev", "Google Research", "TimesFM 2.0", "2026-10-30", [
        ("Google Research Blog", "TimesFM 2.0: Zero-Shot Time-Series Foundation Model", "Google Research released TimesFM 2.0 with covariate support and 500M parameters."),
        ("Hugging Face Blog", "TimesFM 2.0 Checkpoints Added to Hugging Face Hub", "Open weights for Google Research's TimesFM 2.0 forecasting model are now downloadable."),
    ]),
    ("evt_017", "dev", "Mistral", "Mistral Small 3", "2026-11-02", [
        ("TechCrunch AI", "Mistral launches Mistral Small 3 under Apache 2.0 license", "French AI lab Mistral released a 24B-parameter model optimized for single-GPU serving."),
        ("Hugging Face Blog", "Mistral Small 3 Benchmarks and Quantization Guide", "Evaluating Mistral Small 3 across coding, multilingual, and function-calling tasks."),
    ]),
    ("evt_018", "dev", "NVIDIA", "CUDA 13.0", "2026-11-05", [
        ("Hacker News AI", "NVIDIA Releases CUDA 13.0 with Native FP4 Tensor Kernels", "CUDA 13.0 adds compiler support for Blackwell FP4 matrix multiplication."),
        ("TechCrunch AI", "NVIDIA's CUDA 13.0 update targets faster quantized inference", "New CUDA 13.0 toolkit improves throughput for 4-bit serving frameworks."),
    ]),
    ("evt_019", "dev", "OpenAI", "OpenAI Realtime API v2", "2026-11-08", [
        ("OpenAI News", "Realtime API v2 Brings Low-Latency Voice Agents to WebRTC", "OpenAI updated its Realtime API with 180ms voice turn-taking and barge-in handling."),
    ]),
    ("evt_020", "dev", "Hugging Face", "SmolAgents 1.5", "2026-11-10", [
        ("Hugging Face Blog", "SmolAgents 1.5: Sandboxed Code-Action Agents", "Hugging Face updated SmolAgents with Docker and WebAssembly tool sandboxes."),
    ]),
    ("evt_021", "dev", "Microsoft", "Azure AI Foundry Edge", "2026-11-12", [
        ("Microsoft Research", "On-Device Model Routing for Hybrid Edge-Cloud Assistants", "Microsoft Research details confidence-based routing between local 3B models and cloud."),
    ]),
    ("evt_022", "dev", "MIT Energy", "AI Data Center Grid", "2026-11-14", [
        ("MIT Tech Review AI", "How Grid Constraints Are Reshaping AI Data Center Siting", "Utilities and hyperscalers turn to behind-the-meter gas and nuclear contracts."),
    ]),

    # --- HELD-OUT SPLIT (2026-11-18 to 2026-12-10, strict chronological separation) ---
    ("evt_023", "held_out", "OpenAI", "GPT-5.1 Mini", "2026-11-18", [
        ("OpenAI News", "Introducing GPT-5.1 Mini for Cost-Efficient Agent Loops", "OpenAI launched GPT-5.1 Mini, cutting reasoning token costs by 60% for batch pipelines."),
        ("TechCrunch AI", "OpenAI debuts GPT-5.1 Mini to slash agent inference bills", "GPT-5.1 Mini brings GPT-5-class tool calling at a fraction of the price."),
        ("Hacker News AI", "GPT-5.1 Mini API pricing and latency test", "Early developer tests show GPT-5.1 Mini hits 140 tokens/sec on structured JSON."),
        ("Hugging Face Blog", "Comparing GPT-5.1 Mini Against Open 32B Models", "Independent benchmark comparing GPT-5.1 Mini with Qwen 3 32B on extraction."),
    ]),
    ("evt_024", "held_out", "Anthropic", "Claude 4.5 Sonnet", "2026-11-21", [
        ("TechCrunch AI", "Anthropic updates Claude 4.5 Sonnet with persistent memory tools", "Anthropic's Claude 4.5 Sonnet release adds native file-state caching for coding agents."),
        ("MIT Tech Review AI", "Anthropic sharpens developer focus with Claude 4.5 Sonnet", "New Sonnet update improves long-running software maintenance accuracy."),
        ("Hacker News AI", "Claude 4.5 Sonnet released with improved tool-use", "Developers report fewer syntax errors in multi-file diffs with Claude 4.5 Sonnet."),
    ]),
    ("evt_025", "held_out", "Google DeepMind", "Gemma 3 4B", "2026-11-24", [
        ("Google DeepMind Blog", "Gemma 3 4B: Open Multimodal Weights for Edge Devices", "Google DeepMind released Gemma 3 4B with vision-language support and 128k context."),
        ("Hugging Face Blog", "Fine-Tuning Gemma 3 4B on Consumer Hardware", "A practical guide to QLoRA fine-tuning Gemma 3 4B on a single 16 GB GPU."),
        ("Ollama Releases", "Ollama adds Gemma 3 4B official vision-language weights", "Pull gemma3:4b in Ollama for local multimodal image and text analysis."),
    ]),
    ("evt_026", "held_out", "Ollama", "Ollama 0.9.0", "2026-11-27", [
        ("Ollama Releases", "Ollama v0.9.0 Introduces Constrained JSON Schema Decoding", "Ollama 0.9.0 adds grammar-constrained structured outputs and model keep-alive controls."),
        ("Hacker News AI", "Ollama 0.9.0 brings strict JSON schema enforcement", "Local LLM apps can now enforce Pydantic schemas directly inside Ollama 0.9.0."),
    ]),
    ("evt_027", "held_out", "Hugging Face", "Transformers v5.1", "2026-11-29", [
        ("Hugging Face Transformers Releases", "Transformers v5.1.0: Native ONNX Export and CPU Quantization", "Transformers v5.1 streamlines INT8 dynamic quantization for x86-64 and ARM64 CPUs."),
        ("Hugging Face Blog", "Deploying Transformers v5.1 Models on CPU Servers", "Benchmarks of INT8 ONNX embedding and classification pipelines in Transformers v5.1."),
    ]),
    ("evt_028", "held_out", "Microsoft Research", "AgentEval", "2026-12-01", [
        ("Microsoft Research", "AgentEval: Reproducible Failure Auditing for Tool-Using Agents", "Microsoft Research released AgentEval to measure recovery rates under API outages."),
        ("arXiv CS.AI Papers", "AgentEval: Standardized Reliability Benchmarks for Multi-Step Agents", "Paper introducing fault-injection benchmarks for autonomous LLM workflows."),
    ]),
    ("evt_029", "held_out", "California Policy", "CA AI Safety Reporting", "2026-12-03", [
        ("MIT Tech Review AI", "California Passes Compute-Threshold Incident Reporting Rule", "Frontier AI developers operating in California must report severe model safety incidents."),
        ("TechCrunch AI", "California finalizes AI safety incident reporting framework", "New state regulation mandates third-party red-teaming disclosures for large clusters."),
    ]),
    ("evt_030", "held_out", "arXiv Embedding", "Matryoshka Embeddings", "2026-12-05", [
        ("arXiv CS.AI Papers", "Adaptive Matryoshka Sentence Embeddings for Low-Memory Retrieval", "Truncating 384d embeddings to 128d retains 97% Recall@10 on news clustering."),
    ]),
    ("evt_031", "held_out", "arXiv Deduplication", "News Event Clustering", "2026-12-06", [
        ("arXiv CS.AI Papers", "Incremental Centroid Clustering with Entity Guards for News Streams", "Combining dense embeddings with entity conflict penalties reduces false merges by 41%."),
    ]),
    ("evt_032", "held_out", "Google Research", "WeatherNext 2", "2026-12-07", [
        ("Google Research Blog", "WeatherNext 2: Probabilistic Global Ensemble Forecasting", "Google Research published an ensemble diffusion model for 15-day weather forecasts."),
    ]),
    ("evt_033", "held_out", "OpenAI", "OpenAI Codex CLI 2.0", "2026-12-08", [
        ("OpenAI News", "Codex CLI 2.0 Adds Sandboxed Local Test Verification", "OpenAI updated its open-source terminal agent with automated rollback on test failures."),
        ("Hacker News AI", "OpenAI Codex CLI 2.0 open-sourced on GitHub", "New CLI release supports local Ollama endpoints alongside cloud models."),
    ]),
    ("evt_034", "held_out", "TechCrunch Funding", "AI Infrastructure CapEx", "2026-12-10", [
        ("TechCrunch AI", "Inference Startups Raise $400M as Enterprises Shift to Smaller Models", "Investors back 4B-class edge inference and CPU optimization startups in Q4 2026."),
    ]),
]


def build_dataset() -> dict:
    articles = []
    art_id = 1
    event_to_articles: dict[str, list[dict]] = {}

    for evt_id, split, org, product, date_str, items in EVENTS_SPEC:
        event_to_articles[evt_id] = []
        for idx, (source, title, summary) in enumerate(items):
            rec = {
                "eval_id": f"art_{art_id:04d}",
                "title": title,
                "summary": summary,
                "published_at": f"{date_str}T{10 + idx:02d}:00:00Z",
                "source": source,
                "organization": org,
                "product_or_model": product,
                "event_id": evt_id,
                "split": split,
                "provenance": "synthetic_realistic",
            }
            articles.append(rec)
            event_to_articles[evt_id].append(rec)
            art_id += 1

    # Add explicit exact & near-duplicate synthetic articles to key events for completeness
    dup_additions = [
        ("evt_001", "dev", "Hacker News AI", "OpenAI Announces GPT-5 with Native Tool Reasoning", "OpenAI today introduced GPT-5, featuring unified chain-of-thought reasoning and native API tool execution."),
        ("evt_005", "dev", "Hacker News AI", "Gemini 3 Pro: Advancing Multimodal Reasoning at 2M Context!", "Google DeepMind introduced Gemini 3 Pro with native video, audio, and code understanding."),
        ("evt_023", "held_out", "Hacker News AI", "Introducing GPT-5.1 Mini for Cost-Efficient Agent Loops", "OpenAI launched GPT-5.1 Mini, cutting reasoning token costs by 60% for batch pipelines."),
        ("evt_025", "held_out", "Hacker News AI", "Gemma 3 4B: Open Multimodal Weights for Edge Devices!", "Google DeepMind released Gemma 3 4B with vision-language support and 128k context."),
    ]
    for evt_id, split, source, title, summary in dup_additions:
        base = event_to_articles[evt_id][0]
        rec = {
            "eval_id": f"art_{art_id:04d}",
            "title": title,
            "summary": summary,
            "published_at": base["published_at"],
            "source": source,
            "organization": base["organization"],
            "product_or_model": base["product_or_model"],
            "event_id": evt_id,
            "split": split,
            "provenance": "synthetic_duplicate",
        }
        articles.append(rec)
        event_to_articles[evt_id].append(rec)
        art_id += 1

    # Construct labeled pairs strictly within each split (zero cross-split leakage)
    pairs = []
    pair_id = 1
    for split_name in ("dev", "held_out"):
        split_arts = [a for a in articles if a["split"] == split_name]
        # 1. All positive same-event pairs
        for evt_id, evt_arts in event_to_articles.items():
            if not evt_arts or evt_arts[0]["split"] != split_name:
                continue
            for a, b in combinations(evt_arts, 2):
                if a["title"].rstrip("!") == b["title"].rstrip("!") and a["summary"] == b["summary"]:
                    rel = "exact_duplicate" if a["title"] == b["title"] else "near_duplicate"
                else:
                    rel = "same_event"
                pairs.append({
                    "pair_id": f"pair_{pair_id:04d}",
                    "split": split_name,
                    "article_a": a["eval_id"],
                    "article_b": b["eval_id"],
                    "relationship": rel,
                    "is_same_event": True,
                })
                pair_id += 1

        # 2. Hard negative pairs: same organization or overlapping terminology across different events
        neg_added = 0
        for i in range(len(split_arts)):
            for j in range(i + 1, len(split_arts)):
                a, b = split_arts[i], split_arts[j]
                if a["event_id"] == b["event_id"]:
                    continue
                same_org = a["organization"] == b["organization"]
                same_src_cat = a["source"] == b["source"]
                if same_org or (same_src_cat and neg_added % 2 == 0) or ((i + j) % 17 == 0):
                    rel = "related_distinct" if same_org else "unrelated"
                    pairs.append({
                        "pair_id": f"pair_{pair_id:04d}",
                        "split": split_name,
                        "article_a": a["eval_id"],
                        "article_b": b["eval_id"],
                        "relationship": rel,
                        "is_same_event": False,
                    })
                    pair_id += 1
                    neg_added += 1

    with (DATASETS_DIR / "articles.jsonl").open("w") as f:
        for a in articles:
            f.write(json.dumps(a) + "\n")

    with (DATASETS_DIR / "pairs.jsonl").open("w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")

    return {
        "articles": len(articles),
        "events": len(EVENTS_SPEC),
        "pairs": len(pairs),
        "split_articles": dict(Counter(a["split"] for a in articles)),
        "split_pairs": dict(Counter(p["split"] for p in pairs)),
        "relationships": dict(Counter(p["relationship"] for p in pairs)),
    }


if __name__ == "__main__":
    summary = build_dataset()
    print(json.dumps(summary, indent=2))
