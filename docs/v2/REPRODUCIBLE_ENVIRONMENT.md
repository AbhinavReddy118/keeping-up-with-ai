# Reproducible Environment Guide (macOS & Linux)

## 1. Current V2 Environment Inspection (Phase 3V Stage 1)
- **Workspace:** `/Users/apple/Desktop/Projects/ai_news_digest_v2`
- **Python Executable:** `/Users/apple/Desktop/Projects/ai_news_digest_v2/.venv/bin/python` (`Python 3.11.15`)
- **Package Resolution:** `keeping_up_with_ai` resolves exclusively to `/Users/apple/Desktop/Projects/ai_news_digest_v2/src/keeping_up_with_ai/__init__.py`.
- **Shared Bridge Removed:** `v1_deps.pth` has been removed and replaced by a standalone V2 `.venv` (`61` packages installed via `uv`: `fastapi==0.168.0`, `starlette==1.10.0`, `httpx2==2.18.1`, `anyio==4.16.0`, `torch==2.15.0`, `transformers==5.27.1`, `scikit-learn==1.9.1`, `numpy==2.4.6`, `pytest==9.2.0`).
- **Verification:** `ZERO_V1_REFERENCES_VERIFIED` (`sys.path` contains zero V1 paths), `FASTAPI_OK: AI News Dashboard`, CLI `--help` verified, and `308 passed in 16.55s` with **0 deprecation warnings**.

## 2. Consolidated Approval Request for Standalone V2 `.venv`
To eliminate `v1_deps.pth` completely without touching V1, approve creating a fresh standalone `.venv_v2` (~1.2–1.5 GB disk for `torch` + `transformers` + `scikit-learn` + `fastapi`):
```bash
python3.11 -m venv .venv_standalone
.venv_standalone/bin/pip install -e ".[dev,eval,embeddings]"
```

## 3. Future Ubuntu Linux (Intel N150) Setup
```bash
sudo apt-get update && sudo apt-get install -y python3.11 python3.11-venv sqlite3
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev,eval,embeddings]"
```
*(Install `ollama` and run `ollama pull qwen3:4b` for local CPU fallback.)*
