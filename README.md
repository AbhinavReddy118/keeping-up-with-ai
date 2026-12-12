# Keeping Up With AI (V2 Development)

A personal AI news digest that collects important AI updates, analyzes them locally, and ranks them by importance.

## Directory Structure

```text
ai_news_digest_v2/
├── src/keeping_up_with_ai/
│   ├── cli.py                 # Batch pipeline CLI (`ai-news-digest`)
│   ├── config/                # Settings (.env) and RSS source registry
│   ├── database/              # SQLite connection, CRUD, retention, DB audit
│   ├── ingestion/             # RSS/Atom fetching, normalization, HTML enrichment, health
│   ├── processing/            # Deduplication & arXiv budget gating
│   ├── llm/                   # Provider abstraction (Mock, Ollama, OpenAI-compatible), batch & prompts
│   ├── ranking/               # Deterministic 5-factor importance scoring
│   ├── delivery/              # Telegram Bot API delivery & deduplication
│   ├── pipeline/              # Continuous monitor (`ai-news-monitor`) & batch orchestration
│   └── web/                   # FastAPI dashboard (`ai-news-web`), Jinja2 templates & static CSS
├── tests/
│   ├── unit/                  # Isolated unit tests
│   └── integration/           # Pipeline, monitor, web, and evaluation integration tests
├── evaluation/                # Phase 0.2–0.4 datasets and evaluation runners
├── examples/                  # Standalone demonstration scripts
├── deploy/macos/              # macOS launchd plists and shell wrappers
├── scripts/                   # Operational utility scripts (labeling CLI)
├── docs/v2/                   # V2 architecture, baselines, and phase reports
├── data/                      # Local SQLite database (gitignored)
├── logs/                      # Runtime logs (gitignored)
├── pyproject.toml             # Authoritative packaging, dependencies, CLI & pytest config
├── requirements.txt           # Runtime dependency list
└── .env.example               # Safe environment template
```

## Setup & Installation

Create or activate a virtual environment and install the package in editable mode:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

For safe offline development, copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

By default, `.env.example` configures `LLM_PROVIDER=mock` and `TELEGRAM_ENABLED=false` so development and tests never call external APIs or send Telegram messages.

## Running the Application

Installed CLI entry points (or `python -m ...`):

```bash
# Single batch pipeline run
ai-news-digest --output text
# or: python -m keeping_up_with_ai.cli --output text

# Continuous monitor
ai-news-monitor
# or: python -m keeping_up_with_ai.pipeline.monitor

# FastAPI web dashboard (http://127.0.0.1:5000)
ai-news-web
# or: python -m uvicorn keeping_up_with_ai.web.app:app --host 127.0.0.1 --port 5000
```

## Runtime Directory & V1/V2 Isolation

- Runtime files (`data/news_digest.db`, `logs/`, `.env`) resolve relative to `BASE_DIR` (the repository root containing `pyproject.toml`, overridable via `AI_NEWS_DIGEST_HOME` or `DATABASE_PATH`).
- V1 (`main` branch in `../ai_news_digest`) and V2 (`develop/v2` branch in `../ai_news_digest_v2`) run in separate Git worktrees with separate `.env`, `data/`, and `logs/` directories.

## Running Tests

```bash
.venv/bin/python -m pytest -q
```

All 261 unit and integration tests run offline using temporary SQLite databases and `MockLLMProvider`.
