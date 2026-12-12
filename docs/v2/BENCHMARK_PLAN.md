# Embedding & Evaluation Benchmark Plan (V2)

## 1. Existing Ranking & Evaluation Baseline

- **Current Ranking Formula (`ranking/scorer.py`):**
  $$\text{score} = 0.40 \cdot \text{relevance} + 0.25 \cdot \text{novelty} + 0.20 \cdot \text{recency} + 0.15 \cdot \text{confidence}$$
  with 7-day recency half-life ($2^{-\Delta\text{days}/7}$, `0.20` fallback for missing dates).
- **Production Analysis Distributions (`data/news_digest.db`, `n = 255` completed):**
  - `relevance_score`: min `0.0`, avg `0.684`, max `1.0`.
  - `novelty`: `incremental` (97), `significant` (86), `unknown` (69), `breakthrough` (3).
  - `event_type`: `unknown` (62), `tool_release` (61), `industry_news` (47), `opinion_editorial` (31), `model_release` (27), `research_paper` (11), `business_partnership` (11), `regulation_policy` (5).
- **Telegram Threshold:** Configured `TELEGRAM_MIN_SCORE=0.0` in V1 `.env` (`0.6` in `README.md` example).
- **Gold-Standard Labeled Dataset (`evaluation/phase_0_2_labels.jsonl`):** `150` stratified articles (`68 INTERESTING`, `64 MUST_KNOW`, `18 NOISE`).
- **Laya Phase 0.3 / 0.4 Baseline (Corrected 3-Way ArgMax, `reports/phase_0_3_laya_evaluation_corrected.md` & `phase_0_4_laya_ablation.md`):**
  - Overall accuracy: **42.00%** (63/150); `MUST_KNOW` recall: **37.50%** (24/64); `NOISE` recall: **5.56%** (1/18).
  - Phase 0.4 conclusion: Laya zero-shot gating cannot achieve `>= 20%` compute savings without dropping `MUST_KNOW` recall below safe limits (`59.38%` recall at `P(NOISE) < 0.25`).

## 2. Candidate Embedding Models (for Dedup & Event Clustering)

> **Environment Status:** `torch 2.14.0`, `transformers 5.17.0`, `scikit-learn 1.9.1`, `numpy 2.4.6` are installed in `.venv`; `sentence-transformers` and `onnxruntime` are **not** installed. No embedding model weights are currently downloaded.

| Model | Params / Size | Dims | CPU Latency (Est.) | RAM (Est.) | License | x86-64 / ARM64 | AI News Suitability |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| **`all-MiniLM-L6-v2`** | 22M (~90 MB) | 384 | Very Fast (~10–25ms/doc) | ~250 MB | Apache 2.0 | Yes / Yes | Strong baseline for short title+summary similarity |
| **`BAAI/bge-small-en-v1.5`** | 33M (~130 MB) | 384 | Fast (~15–35ms/doc) | ~300 MB | MIT | Yes / Yes | Higher semantic retrieval accuracy on technical English |
| **`intfloat/e5-small-v2`** | 33M (~130 MB) | 384 | Fast (~15–35ms/doc) | ~300 MB | MIT | Yes / Yes | Strong asymmetric retrieval (requires `passage:` prefix) |
| **`nomic-embed-text` (Ollama)** | 137M (~274 MB) | 768 | Moderate | ~500 MB | Apache 2.0 | Yes / Yes | Zero new Python deps if served via existing Ollama |

*Note: Exact latencies and RAM on Intel N150 / Apple Silicon are unverified until benchmarked.*

## 3. Reproducible Benchmark Plan (Blocked Pending Approval)

**Prerequisite:** User approval to install `sentence-transformers` (or `ollama pull nomic-embed-text`) and download ~90–274 MB model weights.

1. **Pairwise Similarity Dataset:** Construct ~60–100 pairs from `data/news_digest.db` across 5 buckets: exact duplicates, near-duplicates (tracking URLs/title edits), same-event cross-source articles (e.g., OpenAI + HN + MIT Tech Review), related-but-distinct events, and unrelated articles.
2. **Measurements:** Record per-article CPU embedding latency (ms), peak RSS memory (`resource.getrusage`), cosine similarity distributions per bucket, and precision/recall/F1 across thresholds `[0.70, 0.75, 0.80, 0.85, 0.90]`.
3. **V2 Target Metrics:** Duplicate P/R, event clustering purity/ARI, `MUST_KNOW` recall (`>= 95%`), ranking `NDCG@10`, notification duplication rate (`0%`), LLM calls/day, end-to-end latency, analysis failure rate (`< 2%`), and peak RAM (`<= 8 GB` on 16 GB HP N150).
