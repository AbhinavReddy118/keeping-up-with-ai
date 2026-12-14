# Provider Configuration Guide (Phase 3C)

## 1. Environment Flags (`.env.example`)
All cloud providers default to **disabled** (`false`) and `LLM_ZERO_COST_ONLY=true`:
- `GROQ_ENABLED=false`, `GROQ_API_KEY=...`, `GROQ_MODEL=openai/gpt-oss-120b` (`10 RPM, 100 RPD, 8,000 TPM, 200,000 TPD`)
- `GEMINI_ENABLED=false`, `GEMINI_API_KEY=...`, `GEMINI_MODEL=gemini-2.5-flash` (public RSS only due to free-tier data terms; resets midnight PT)
- `OPENROUTER_ENABLED=false`, `OPENROUTER_API_KEY=...`, `OPENROUTER_MODEL=meta-llama/llama-3.3-70b-instruct:free` (`20 RPM, 50 RPD` base)
- `OLLAMA_ENABLED=false`, `OLLAMA_MODEL=qwen3:4b`, `OLLAMA_BASE_URL=http://localhost:11434`

To enable routed inference in production/staging:
1. Set `LLM_PROVIDER=routed`
2. Enable `OLLAMA_ENABLED=true` and desired verified cloud providers (`GROQ_ENABLED=true`, etc.) with valid API keys in `.env` (never committed to Git).
3. All HTTP errors and logs pass through `redact_secrets()` so Bearer tokens and API keys are masked with `[REDACTED]`.
