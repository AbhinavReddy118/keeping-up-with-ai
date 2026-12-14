# Keeping Up With AI

**A local-first AI news monitoring and intelligence system.**

Keeping Up With AI collects updates from research labs, open-source communities, technology publications, and research feeds; normalizes and enriches articles; analyzes them with a local LLM; and ranks important developments.

> **Development status (December 2026):** Stable V1 is maintained on [`main`](https://github.com/AbhinavReddy118/keeping-up-with-ai/tree/main). The redesigned V2 is being built on [`develop/v2`](https://github.com/AbhinavReddy118/keeping-up-with-ai/tree/develop/v2). This README covers **both versions** and labels V2 features and benchmarks accordingly. The event-centric dashboard and consolidated Telegram digests are **planned**, not yet released.

## Why build it?

AI announcements are fragmented across company blogs, research papers, release feeds, and tech publications. Collecting headlines is straightforward; understanding which developments matter, connecting reports about the same event, and delivering concise updates without excessive inference is harder.

**V1** established an end-to-end AI news pipeline. **V2** is an engineering redesign focused on reliability, local inference efficiency, semantic event grouping, evaluation, and eventually consolidated intelligence digests.

## V1: Working news digest

The original pipeline:

```text
AI sources → RSS ingestion → deduplication → web enrichment
           → local LLM analysis → importance ranking
           → web dashboard / Telegram alerts
```

V1 includes:

- Seven configured RSS feeds, with scheduled polling.
- URL/title deduplication and HTML enrichment when feeds lack article content.
- Structured local analysis using **Ollama + Qwen3 4B**.
- Article importance scores combining relevance, novelty, recency, and confidence.
- SQLite persistence, a **FastAPI/Jinja2** dashboard, and optional Telegram notifications.
- macOS **launchd** scripts for background monitoring.

The initial architecture exposed important bottlenecks: overlapping coverage of the same announcement, per-article LLM inference, incomplete source summaries, notification overload, and limited resilience and independent ML evaluation.

## V2: Event-centric AI intelligence (in development)

```text
                  RSS / Atom sources
                         │
                         ▼
             Scheduled/conditional polling
                         │
                         ▼
          Normalization + article validation
                         │
                         ▼
    Canonical URLs + fingerprints + deduplication
                         │
                         ▼
                 SQLite article store
                         │
                         ▼
             Web/content enrichment
                         │
            ┌────────────┴────────────┐
            ▼                         ▼
      Local embeddings          Relevance classifier
            │                   (shadow mode)
            ▼                         │
       Event clustering               │
            └────────────┬────────────┘
                         ▼
                Persistent job queue
                         │
                         ▼
          Local Ollama / provider abstraction
                         │
                         ▼
            Output checks + independent ranking
                         │
                         ▼
          Existing dashboard / Telegram alerts
                         │
                         ▼
         Planned: event-centric dashboard and
           consolidated, personalized digests
```

**What V2 adds or improves:**

| Area | V1 | V2 development |
| --- | --- | --- |
| Collection | 7 configured RSS sources | 11 enabled RSS/Atom sources |
| Deduplication | Basic URL/title checks | Canonical URLs, source IDs, fingerprints, near-duplicate candidates |
| Related coverage | Articles handled individually | Local embeddings and incremental semantic event clustering |
| Relevance | Primarily LLM-informed scoring | Lightweight ML relevance classification in shadow mode |
| Analysis | Local Ollama/Qwen3 4B | Optimized local inference, persistent jobs, caching, provider-routing framework |
| Reliability | Separate monitor and batch paths | Shared pipeline, database migrations, retries, worker leases and recovery |
| Delivery | Individual article alerts/dashboard | Current delivery retained; event-level digests planned |

**Guardrails:** Automatic relevance suppression and automatic near-duplicate suppression are **not enabled** while real-world accuracy is being validated. Cloud provider integrations exist but are **disabled by default**; live cloud inference has not been validated.

## News sources

V2 currently configures **11 enabled feeds**:

- OpenAI News
- Google DeepMind Blog
- Google Research Blog
- Microsoft Research
- Hugging Face Blog
- Ollama Releases (Atom)
- Hugging Face Transformers Releases (Atom)
- MIT Technology Review AI
- TechCrunch AI
- Hacker News AI
- arXiv CS.AI papers

The monitor uses source-specific polling intervals (typically 20 minutes, 40 minutes, or 24 hours). Available content varies by feed, and article enrichment is not guaranteed.

## Technology stack

| Area | Stack |
| --- | --- |
| Backend | Python 3.11+, FastAPI, Jinja2 |
| Collection | feedparser, HTTPX, Beautiful Soup |
| Storage | SQLite, WAL, versioned migrations |
| Embeddings | BAAI/bge-small-en-v1.5, PyTorch, Transformers |
| Relevance ML | scikit-learn and deterministic feature processing |
| Local generative AI | Ollama, Qwen3 4B |
| Routing | Provider interfaces, quota tracking, circuit breakers, cache (cloud disabled by default) |
| Delivery | Web dashboard and optional Telegram Bot API |
| Development | pytest, GitHub, macOS launchd scripts |

### AI analysis

The local LLM analyzes available article evidence to produce structured summaries and signals such as topics, key points, entities, models, relevance, novelty, and confidence. Not all generated claims are guaranteed to be correct; source evidence and evaluation remain essential.

## Reported V2 engineering results

The following are **Phase 3V-Final development benchmarks**, reported for an **Apple Silicon MacBook**, not a production deployment:

| Measurement | Result |
| --- | --- |
| Qwen3 4B warm median inference | **5.24 seconds per article** |
| Warm p95 inference | **7.12 seconds** |
| Generation throughput | **44.35 tokens/second** |
| Schema compliance | **30/30** real RSS analysis cases |
| Automated regression suite | **308 passing tests, 0 warnings** |
| Controlled duplicate pairs | **320 pairs**, F1 = 1.0 on that controlled dataset |
| Backpressure simulation | 100, 500, and 1,000 articles, using mock inference |
| Event grouping experiment | 78 articles grouped into 34 events |

The event experiment suggests a **potential 56.4% reduction in per-article LLM calls** in that particular dataset; it is **not yet a measured production inference reduction**. The original 3–4-minute latency was an informal observation, not a controlled identical-workload comparison with the optimized benchmark.

Current Ollama performance improvements include a bounded context window (`num_ctx=4096`), non-thinking generation where supported, a model keep-alive setting, and timing metadata. Performance on the planned Intel N150 home server **has not been measured**.

**Accuracy caveat:** Valid JSON is not the same as factual correctness. Real-world duplicate detection, semantic clustering, relevance classification, and prompt-injection resilience require further validation.

See the [local model benchmark](docs/v2/LOCAL_LLM_BENCHMARK.md), [inference bottleneck analysis](docs/v2/INFERENCE_BOTTLENECK_ANALYSIS.md), and [capacity report](docs/v2/INFERENCE_CAPACITY_REPORT.md) on the **V2 branch**.

## Getting started

Choose which version you want to run. **The instructions below are for V2.** For the existing V1 implementation, use the commands and scripts from the `main` branch.

### 1. Clone V2

```bash
git clone https://github.com/AbhinavReddy118/keeping-up-with-ai.git
cd keeping-up-with-ai
git switch develop/v2
```

### 2. Create an independent Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,eval,embeddings]"
cp .env.example .env
```

For a lightweight mock-based CLI/dashboard installation without the embedding libraries, use:

```bash
python -m pip install -e ".[dev]"
```

For environment details see [V2 reproducibility notes](https://github.com/AbhinavReddy118/keeping-up-with-ai/blob/develop/v2/docs/v2/REPRODUCIBLE_ENVIRONMENT.md).

### 3. Run the V2 application safely

The template `.env.example` defaults to **mock LLM inference** and **disabled Telegram delivery**. The commands below can still fetch RSS sources from the internet.

```bash
# One batch of ingestion, analysis and ranking
ai-news-digest --output text --no-delivery

# Continuous monitoring (run separately)
ai-news-monitor

# Existing dashboard
ai-news-web
```

Open **http://127.0.0.1:5000**.

Alternative dashboard command:

```bash
python -m uvicorn keeping_up_with_ai.web.app:app --host 127.0.0.1 --port 5000
```

### 4. Optional local Ollama inference

Install [Ollama](https://ollama.com/) separately, then download the local model:

```bash
ollama pull qwen3:4b
ollama list
```

In your private `.env`:

```dotenv
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:4b
LLM_BASE_URL=http://localhost:11434
TELEGRAM_ENABLED=false
```

The model weights are not shipped with this repository. Actual inference speed depends on hardware, model settings, and content length.

### 5. Feature flags and provider safety

Example V2 feature flags (see `.env.example` for the full configuration):

```dotenv
EVENT_CLUSTERING_ENABLED=false
RELEVANCE_CLASSIFICATION_ENABLED=false
RELEVANCE_SHADOW_MODE=true
LLM_ZERO_COST_ONLY=true
GROQ_ENABLED=false
GEMINI_ENABLED=false
OPENROUTER_ENABLED=false
```

The selected real embedding model is **BAAI/bge-small-en-v1.5**, but the sample environment uses mock embeddings by default. Installing dependencies does not automatically enable neural event clustering or relevance filtering.

The cloud provider adapters are infrastructure for future authorized use; keep them disabled unless eligibility, quotas, privacy, and zero-cost behavior have been independently checked.

### 6. Optional Telegram article alerts

```dotenv
TELEGRAM_ENABLED=true
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
TELEGRAM_MIN_SCORE=0.6
TELEGRAM_LIMIT=5
```

Telegram currently supports article-level notifications. Consolidated **event-level** digests are part of the planned Phase 4 experience.

**Never commit `.env`, API keys, bot tokens, personal databases, model weights, logs, or virtual environments.**

## Repository structure (V2 branch)

```text
src/keeping_up_with_ai/
├── cli.py             # Batch CLI
├── config/            # Settings and source registry
├── database/          # SQLite storage, migrations, retention
├── ingestion/         # RSS/Atom fetching and enrichment
├── processing/        # Normalization, quality filters, deduplication
├── embeddings/        # Local vector generation and cache
├── events/            # Incremental event clustering
├── relevance/         # ML classifier and shadow-mode policy
├── llm/               # Ollama, routing, quotas, cache, prompt schemas
├── pipeline/          # Shared engine, worker, monitor, orchestration
├── ranking/           # Importance scoring and safety guards
├── delivery/          # Telegram delivery
└── web/               # FastAPI, templates, static assets

tests/                 # Unit and integration tests
evaluation/            # Datasets, evaluations and benchmarks
docs/v2/               # Architecture documents and progress reports
deploy/macos/           # macOS service scripts
data/                   # Local database (gitignored)
```

## Testing (V2)

```bash
.venv/bin/python -m pytest -q
```

**Last reported checkpoint:** 308 tests passing with zero warnings. This is a historical development result, not a guarantee for every new change or operating system.

## Status and roadmap

| Phase | Scope | Status |
| --- | --- | --- |
| 0–1 | Repository architecture, shared pipeline, SQLite reliability | Implemented |
| 2 | Intelligent ingestion and persistent duplicate detection | Implemented, ongoing accuracy evaluation |
| 3 | Embeddings, event clustering, relevance ML, local inference, reliability | Implemented; independent real-world ML validation remains |
| 4 | Event-centric dashboard and consolidated Telegram digests | Planned |
| 5 | Final quality, usefulness, and performance evaluations | Planned |
| 6 | Low-power home-server deployment and hardware benchmarks | Planned |
| 7 | Release and portfolio documentation | Planned |

### Current limitations

- **V2 is an active development branch**, not a final release.
- Relevance classification remains in **shadow mode** pending independent human labels and validation.
- Near-duplicate suppression is not automatically enabled.
- Some RSS feeds contain little usable article content; enrichment can fail or be blocked.
- The current web and Telegram interfaces are **article-centric**, not the planned event intelligence experience.
- Local analysis can contain factual errors or miss nuance.
- Cloud inference providers remain disabled by default and have not been live-validated.
- Home-server throughput and uptime have not been established.

## Further reading

- [V2 documentation folder](https://github.com/AbhinavReddy118/keeping-up-with-ai/tree/develop/v2/docs/v2)
- [Validation register](https://github.com/AbhinavReddy118/keeping-up-with-ai/blob/develop/v2/docs/v2/PHASE_3V_VALIDATION_REGISTER.md)
- [Local LLM benchmark](https://github.com/AbhinavReddy118/keeping-up-with-ai/blob/develop/v2/docs/v2/LOCAL_LLM_BENCHMARK.md)
- [Independent V2 environment setup](https://github.com/AbhinavReddy118/keeping-up-with-ai/blob/develop/v2/docs/v2/REPRODUCIBLE_ENVIRONMENT.md)

---

**Project goal:** Move beyond isolated AI headlines toward a reliable, evaluated, affordable system that explains **what changed, why it matters, and which sources support it**.
