# Home Server Readiness Checklist (Ubuntu Server / Intel N150 / 16 GB RAM)

| Area | Requirement | Current Status | Action Needed Before Phase 5 |
| --- | --- | --- | --- |
| **Python Packaging** | Isolated `.venv`, zero V1 `.pth` references | **Ready** | Replicate `pip install -e .` on Ubuntu 24.04 LTS |
| **Database** | SQLite WAL, `foreign_keys=ON`, migrations `001`–`008` | **Ready** | Reset historical `AUDIT-01` mega-cluster (`id=1`) on V2 DB |
| **Ollama Service** | `qwen3:4b` with `num_ctx=4096`, `keep_alive=10m` | **Partial** | Create `systemd` dependency `After=ollama.service` & startup health check |
| **Background Execution** | Continuous monitor + worker + digest scheduler | **Partial** | Author & verify `deploy/linux/*.service` and `*.timer` units |
| **Web Dashboard** | FastAPI + Uvicorn behind local reverse proxy / LAN | **Ready** | Bind `127.0.0.1` or LAN-restricted reverse proxy; add `/health` check for Ollama |
| **Notifications** | Telegram bot token + chat ID + `TELEGRAM_DELIVERY_MODE=digest` | **Disabled** | Enable explicitly only after digest formatting & cluster quality sign-off |
| **Backups & Retention** | Online SQLite backup API + archive DB rotation | **Ready** | Schedule daily `sqlite3.Connection.backup()` timer |
| **Zero-Cost Guardrails** | Cloud LLM providers disabled; local-only inference | **Ready** | Keep cloud providers disabled in production `.env` |
