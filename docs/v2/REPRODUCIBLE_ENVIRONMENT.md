# Reproducible Environment Guide (macOS & Linux)

## 1. Current V2 Environment Inspection (Phase 3V Stage 1)
- **Workspace:** `/Users/apple/Desktop/Projects/ai_news_digest_v2`
- **Python Executable:** `/Users/apple/Desktop/Projects/ai_news_digest_v2/.venv/bin/python` (`Python 3.11.15`)
- **Package Resolution:** `keeping_up_with_ai` resolves exclusively to `/Users/apple/Desktop/Projects/ai_news_digest_v2/src/keeping_up_with_ai/__init__.py`.
- **Shared Bridge (`v1_deps.pth`):** `.venv/lib/python3.11/site-packages/v1_deps.pth` currently points to `/Users/apple/Desktop/Projects/ai_news_digest/.venv/lib/python3.11/site-packages` for third-party libraries (`fastapi==0.141.1`, `starlette==1.6.0`, `httpx==0.28.1`, `anyio==4.15.1`, `torch==2.14.0`, `transformers==5.17.0`, `scikit-learn==1.9.1`, `numpy==2.4.6`, `pytest==9.1.1`).
- **Deprecation Warnings Origin:** Both pytest warnings (`StarletteDeprecationWarning` and `BlockingPortal` `DeprecationWarning`) originate inside V1's `fastapi/testclient.py` & `starlette/testclient.py`, not in `keeping_up_with_ai`.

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
