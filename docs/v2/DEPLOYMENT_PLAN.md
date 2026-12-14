# Platform Portability & HP Home Server Deployment Plan

## 1. Platform Compatibility Matrix

| Component | macOS (Dev) | Ubuntu x86-64 (HP N150) | Ubuntu ARM64 (Ampere A1) | Action Needed for V2 |
| :--- | :--- | :--- | :--- | :--- |
| **Python 3.11+** | Native | Native (`apt` / `uv` / `venv`) | Native | Pin Python >= 3.11, keep `pyproject.toml` / `requirements.txt` |
| **Core Deps** (`fastapi`, `uvicorn`, `httpx`, `bs4`, `feedparser`, `dotenv`) | Pure Python | Pure Python | Pure Python | Portable as-is |
| **Embeddings** (`torch` + `transformers` / `onnxruntime` / Ollama) | MPS / CPU | CPU (x86-64 AVX2) | CPU (ARM64 NEON) | Prefer CPU/ONNX or Ollama embeddings; avoid MPS-only code |
| **Ollama (`qwen3:4b`)** | `/usr/local/bin/ollama` | `systemd` service | `systemd` service (ARM64 binary) | Use `LLM_BASE_URL` env var (`http://127.0.0.1:11434`) |
| **SQLite** | Built-in | Built-in | Built-in | Enable `WAL`, `busy_timeout=5000`, `foreign_keys=ON` |
| **Process Manager** | `launchd` (`scripts/*.plist`) | `systemd` units | `systemd` units | Add `deploy/systemd/*.service` templates; fix macOS plist |
| **Date Formatting** (`web/app.py:41`) | `%-d` works (BSD/macOS) | `%-d` works (glibc Linux) | `%-d` works (glibc Linux) | Keep helper; note Windows incompatibility if ever needed |

## 2. HP Laptop Production Deployment Strategy (Intel N150, 4 cores, 16 GB RAM, ~119 GB disk)

- **OS:** Ubuntu Server 24.04 LTS (minimal install, headless, lid-close ignore configured in `/etc/systemd/logind.conf`).
- **Python Environment:** Dedicated `.venv` under `/opt/ai-news-digest/.venv` (or `/home/<user>/ai-news-digest/.venv`) owned by a non-root service user (`ai-digest`).
- **Network, SSH & Firewall:**
  - SSH key-only authentication (`PasswordAuthentication no`, `PermitRootLogin no`).
  - `ufw` default-deny incoming; allow SSH (`22/tcp`) only.
  - **Private Dashboard Access:** Bind FastAPI (`uvicorn`) to `127.0.0.1:5000` only; access remotely via Tailscale or SSH tunnel (`ssh -L 5000:127.0.0.1:5000 ...`)—never expose port 5000 publicly without auth.
- **Services (`systemd`):**
  1. `ollama.service`: Runs Ollama daemon on `127.0.0.1:11434` with `OLLAMA_MAX_LOADED_MODELS=1` (fits `qwen3:4b` 2.5 GB comfortably in 16 GB RAM).
  2. `ai-digest-monitor.service`: Runs unified continuous pipeline with `Restart=always`, `RestartSec=10`, `EnvironmentFile=/opt/ai-news-digest/.env`.
  3. `ai-digest-web.service`: Runs `uvicorn web.app:app --host 127.0.0.1 --port 5000` with `Restart=always`.
- **Storage, Backups & Retention:**
  - Live SQLite DB + archive DB on local SSD; `retention.py` prunes/archives articles > 30 days.
  - Daily `systemd` timer running `sqlite3 ... ".backup ..."` to `/var/backups/ai-news-digest/` (7–14 day rotation).
- **Logging & Resource Monitoring:**
  - `journald` (`StandardOutput=journal`) with `SystemMaxUse=500M` cap.
  - `/status` endpoint + lightweight health timer checking `monitor_heartbeat` and disk space (`df`).
- **Power / Network Recovery:**
  - BIOS "Restore on AC Power Loss" (if supported); `systemd` auto-starts `ollama` and `ai-digest-*` services on boot; exponential source backoff + SQLite `article_pipeline_state` ensures clean resume after Wi-Fi/internet drops.
