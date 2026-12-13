# Phase 2 Source Research Report

**Date:** 2026-12-13
**Verification Method:** Single polite HTTP GET (`User-Agent: AI-News-Digest-Research/2.0`, 6s timeout) parsed with `feedparser`, strictly separate from automated tests.

## 1. Candidate Evaluation Matrix

| Candidate | Category | Endpoint Tested | HTTP / Entries | Decision | Rationale |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Google Research Blog** | Official Lab | `https://research.google/blog/rss/` | `200` / `84` | **INCLUDE** | Official RSS; covers broader Google AI research beyond DeepMind. |
| **Ollama Releases** | Open-Source Eng | `https://github.com/ollama/ollama/releases.atom` | `200` / `10` | **INCLUDE** | Official GitHub Atom; zero-noise release notes for local inference runtime. |
| **HF Transformers Releases** | Open-Source Eng | `https://github.com/huggingface/transformers/releases.atom` | `200` / `2` | **INCLUDE** | Official GitHub Atom; tracks major model/architecture support releases. |
| **TechCrunch AI** | Industry News | `https://techcrunch.com/category/artificial-intelligence/feed/` | `200` / `20` | **INCLUDE** | Official RSS; complements MIT Tech Review AI on industry/funding/policy. |
| **arXiv cs.LG / cs.CL** | Academic | `https://rss.arxiv.org/rss/cs.LG`, `/cs.CL` | `200` / `0` (weekend) | **DEFER** | Valid RSS, but `cs.AI` already consumes 59.3% of DB rows; defer until Phase 3 clustering. |
| **NVIDIA AI Blog** | Official Lab | `https://blogs.nvidia.com/blog/category/artificial-intelligence/feed/` | `404` | **EXCLUDE** | Endpoint returned HTTP 404. |
| **VentureBeat AI** | Industry News | `https://venturebeat.com/category/ai/feed/` | `429` | **EXCLUDE** | Immediate HTTP 429 rate-limit; unreliable for unattended polling. |
| **Anthropic News** | Official Lab | `https://www.anthropic.com/news/rss.xml` | `404` | **EXCLUDE** | No official public RSS/Atom feed. |
| **Meta AI Blog** | Official Lab | `https://ai.meta.com/blog/rss/` | `200` / `0` (HTML) | **EXCLUDE** | Returns HTML page with 0 RSS/Atom entries. |
| **LangChain Blog** | Open-Source Eng | `https://blog.langchain.dev/rss/` | `200` / `0` (HTML) | **EXCLUDE** | Returns HTML with 0 RSS/Atom entries. |
| **Simon Willison AI** | Dev Community | `https://simonwillison.net/tags/ai/atom/` | `404` | **EXCLUDE** | Tested tag Atom path returned HTTP 404. |

## 2. How to Add a New Source in V2

Add a single dictionary entry to `DEFAULT_SOURCES` in `src/keeping_up_with_ai/config/sources.py` with `source_id`, `name`, `url`, `type`, `category`, `trust_tier`, `poll_interval_seconds`, `priority`, `extraction_strategy`, `timeout_seconds`, and `enabled`. `get_sources()` validates uniqueness and schema at startup, and `ContinuousMonitor.init_source_states()` syncs it into `source_state` automatically with zero changes to polling or pipeline code.
