# Free-Tier LLM Provider Research (Phase 3C Preparation)

**Verification Date:** 2026-12-14  
**Scope:** Research-only evaluation for Phase 3C multi-provider routing. No accounts created, no API keys obtained, no billing activated.

## 1. Candidate Comparison Matrix

| Provider | Free-Tier Status | Free Quotas / Limits | Billing / Card | Privacy / Retention | Structured JSON & API | Verdict |
|---|---|---|---|---|---|---|
| **Groq (Free Plan)** | Active | **10 RPM, 100 RPD, 8,000 TPM, 200,000 TPD** (text models; org-level) | Not required | Standard API terms; check console | OpenAI-compatible, JSON mode | **Shortlist #1 (Primary Cloud)** |
| **Google Gemini API (Free Tier)** | Active (Flash / Flash-Lite) | Dynamic per-project RPM/TPM/RPD in AI Studio; RPD resets midnight PT | Not required | **Caution:** Free-tier inputs/outputs may be used for training/human review | Native + OpenAI-compatible, JSON schema | **Shortlist #2 (Secondary Cloud; public RSS only)** |
| **OpenRouter (`:free` variants)** | Active | **20 RPM, 50 RPD** (base free; 1,000 RPD with >=$10 credit) | Not required | Varies by upstream `:free` host | OpenAI-compatible | **Shortlist #3 (Tertiary Failover)** |
| **Cerebras Inference** | Free Trial / Launchpad | ~5–30 RPM, 30k–150k TPM, ~1M TPD; ~8,192 context cap | Not required for trial | Provider terms apply | OpenAI-compatible | **Optional Backup (trial expiration risk)** |
| **GitHub Models** | Prototyping Only | ~50–150 RPD per model, ~8k payload cap | GitHub account | Prototyping/eval terms | Azure AI Inference / OpenAI-like | **Excluded** (not for production polling) |
| **Hugging Face Inference Providers** | No recurring free grant | **$0/mo** for Free users (`402 Payment Required` after trial) | Credits / PRO ($2/mo) | Upstream provider terms | OpenAI-compatible router | **Excluded** (paid after trial) |
| **Local Ollama (`qwen3:4b`)** | Always free | Hardware-bound (CPU/RAM on Intel N150 16 GB) | N/A | 100% local & private | Local HTTP `/api/generate` & `/v1` | **Mandatory Offline Fallback** |

## 2. Recommended Phase 3C Routing Order
1. **Groq Free Plan** (fast OpenAI-compatible inference; 100 RPD aligns with Phase 3B selective inference filtering).
2. **Google Gemini Free Tier (`gemini-2.5-flash` / `flash-lite`)** (used only for public news metadata due to free-tier training terms).
3. **OpenRouter `:free`** (50 RPD overflow failover, handling model rotation/deprecation gracefully).
4. **Local Ollama (`qwen3:4b`)** (guaranteed zero-cost fallback when cloud quotas (`429`) or network outages occur).

## 3. Official Documentation References
- Google AI Studio / Gemini API Rate Limits & Terms: `https://ai.google.dev/gemini-api/docs/rate-limits`
- Groq Console Rate Limits: `https://console.groq.com/docs/rate-limits`
- OpenRouter Limits & `:free` Models: `https://openrouter.ai/docs/api-reference/limits`
- Cerebras Inference Docs: `https://inference-docs.cerebras.ai/`
- GitHub Models Docs: `https://docs.github.com/en/github-models`
- Hugging Face Inference Providers Pricing: `https://huggingface.co/docs/inference-providers/pricing`
