import os
from pathlib import Path
from dotenv import load_dotenv


def _resolve_base_dir() -> Path:
    env_home = os.getenv("AI_NEWS_DIGEST_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "pyproject.toml").exists():
        return candidate
    return Path.cwd().resolve()


# Base directory of the project
BASE_DIR = _resolve_base_dir()

# Load environment variables from .env if present
load_dotenv(BASE_DIR / ".env")

# Data directory and SQLite database path
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

_env_db_path = os.getenv("DATABASE_PATH", "").strip()
DATABASE_PATH = Path(_env_db_path).expanduser().resolve() if _env_db_path else (DATA_DIR / "news_digest.db")

# LLM Configuration (defaults to mock provider for safe offline operation)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "mock")
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_BATCH_SIZE = int(os.getenv("LLM_BATCH_SIZE", "10"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))

# Telegram delivery configuration (disabled unless TELEGRAM_ENABLED is set)
TELEGRAM_ENABLED = os.getenv("TELEGRAM_ENABLED", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
TELEGRAM_MIN_SCORE = float(os.getenv("TELEGRAM_MIN_SCORE", "0.0"))
TELEGRAM_LIMIT = max(1, int(os.getenv("TELEGRAM_LIMIT", "5")))

# Laya Shadow Triage Configuration (defaults to false for MVP)
LAYA_ENABLED = os.getenv("LAYA_ENABLED", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
LAYA_MODEL_ID = os.getenv("LAYA_MODEL_ID", "convaiinnovations/laya")

# Continuous Monitor Polling Interval Configuration
MONITOR_POLL_INTERVAL_TIER1_MINUTES = int(os.getenv("MONITOR_POLL_INTERVAL_TIER1_MINUTES", "20"))
MONITOR_POLL_INTERVAL_TIER2_MINUTES = int(os.getenv("MONITOR_POLL_INTERVAL_TIER2_MINUTES", "40"))
MONITOR_POLL_INTERVAL_TIER3_HOURS = int(os.getenv("MONITOR_POLL_INTERVAL_TIER3_HOURS", "24"))
MONITOR_HEARTBEAT_SECONDS = int(os.getenv("MONITOR_HEARTBEAT_SECONDS", "30"))
MONITOR_BATCH_SIZE = int(os.getenv("MONITOR_BATCH_SIZE", "10"))

# ArXiv Analysis Selection Layer Configuration
ARXIV_DAILY_ANALYSIS_BUDGET = int(os.getenv("ARXIV_DAILY_ANALYSIS_BUDGET", "50"))

# Phase 3A: Semantic Embeddings & Event Clustering (feature-flagged, safe defaults)
EVENT_CLUSTERING_ENABLED = os.getenv("EVENT_CLUSTERING_ENABLED", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "mock")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_REVISION = os.getenv("EMBEDDING_REVISION", "main")
EMBEDDING_BATCH_SIZE = max(1, int(os.getenv("EMBEDDING_BATCH_SIZE", "16")))

# Phase 3B: Intelligent Relevance Classification & Selective Inference (safe defaults)
RELEVANCE_CLASSIFICATION_ENABLED = os.getenv("RELEVANCE_CLASSIFICATION_ENABLED", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
RELEVANCE_SHADOW_MODE = os.getenv("RELEVANCE_SHADOW_MODE", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
RELEVANCE_CLASSIFIER_PROVIDER = os.getenv("RELEVANCE_CLASSIFIER_PROVIDER", "mock")
_env_rel_dir = os.getenv("RELEVANCE_ARTIFACT_DIR", "").strip()
RELEVANCE_ARTIFACT_DIR = (
    Path(_env_rel_dir).expanduser().resolve() if _env_rel_dir else (DATA_DIR / "models" / "relevance_v1")
)

# Phase 4.1: Event-Level Analysis & Consolidated Digest Scheduling (safe defaults)
EVENT_ANALYSIS_ENABLED = os.getenv("EVENT_ANALYSIS_ENABLED", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
EVENT_ANALYSIS_BATCH_SIZE = max(1, int(os.getenv("EVENT_ANALYSIS_BATCH_SIZE", "5")))
EVENT_ANALYSIS_MAX_RETRIES = max(0, int(os.getenv("EVENT_ANALYSIS_MAX_RETRIES", "2")))
TELEGRAM_DELIVERY_MODE = os.getenv("TELEGRAM_DELIVERY_MODE", "disabled").strip().lower()
EVENT_DIGEST_INTERVAL_MINUTES = max(1, int(os.getenv("EVENT_DIGEST_INTERVAL_MINUTES", "60")))

