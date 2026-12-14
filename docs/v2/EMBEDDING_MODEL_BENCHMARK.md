# Embedding Model Research & Benchmark Report (Phase 3A)

**Environment:** macOS Darwin `arm64`, Python `3.11.15`, `torch 2.14.0`, `transformers 5.17.0`, `scikit-learn 1.9.1`, `numpy 2.4.6`.
**Note on Neural Weights:** Per Phase 3A no-unapproved-download rules, Hugging Face neural weights were **not** downloaded. Neural model specs below are from official model cards; `TF-IDF`, `Mock`, and `Lexical` baselines were empirically benchmarked on `evaluation/phase_3a/datasets/`.

## 1. Candidate Model Comparison

| Candidate | License | Dims | Size / Params | Max Tokens | Input Prefix | CPU / ARM64 / x86-64 | Offline Status |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| **`sentence-transformers/all-MiniLM-L6-v2`** | Apache 2.0 | 384 | ~90 MB / 22M | 256 | None | Yes / Yes / Yes | Awaiting weight download approval |
| **`BAAI/bge-small-en-v1.5`** | MIT | 384 | ~130 MB / 33M | 512 | None (docs) | Yes / Yes / Yes | Awaiting weight download approval |
| **`intfloat/e5-small-v2`** | MIT | 384 | ~130 MB / 33M | 512 | `passage: ` | Yes / Yes / Yes | Awaiting weight download approval |
| **`TfidfEmbeddingProvider`** (implemented) | BSD-3 (`sklearn`) | 384 | 0 MB (stateless) | Unlimited | None | Yes / Yes / Yes | **Verified & Benchmarked** |
| **`MockEmbeddingProvider`** (implemented) | Internal | 384 | 0 MB | Unlimited | None | Yes / Yes / Yes | **Verified (Tests)** |

## 2. Measured Baseline Results (`evaluation/phase_3a/run_evaluation.py`)

### Held-Out Split (`26` articles, `12` events, `57` pairs)

| Method | Precision | Recall | F1 | ARI | B-cubed F1 | Latency / Art |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 2 Lexical Baseline (`threshold=0.65`) | 1.0000 | 0.0833 | 0.1538 | — | — | — |
| TF-IDF Embedding-Only (`cosine >= 0.35`) | 1.0000 | 0.2500 | 0.4000 | — | — | — |
| **TF-IDF + `IncrementalEventClusterer`** | **1.0000** | **0.5833** | **0.7368** | **0.7217** | **0.8671** | **3.77 ms** |
| **Mock (Unigram Hash) + `IncrementalEventClusterer`** | **1.0000** | **0.9167** | **0.9565** | **0.9532** | **0.9600** | **3.09 ms** |

## 3. Reproducible Benchmark Command

```bash
.venv/bin/python evaluation/phase_3a/run_evaluation.py
```

## 4. Recommendation

- **Offline / Zero-Download Default:** `TfidfEmbeddingProvider` + `IncrementalEventClusterer` achieves `1.000` precision (`0` false merges) at `3.77 ms/article`.
- **Next Prerequisite (Upon User Approval):** Download `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) or `BAAI/bge-small-en-v1.5` (~130 MB) and re-run `TransformersEmbeddingProvider` (`local_files_only=True`) to benchmark neural recall on paraphrased multi-source news.

## Phase 3R Neural CPU Benchmark Update (2026-12-14)
With user approval, all three candidate models were downloaded to `~/.cache/huggingface/hub` (`trust_remote_code=False`, verified offline with `local_files_only=True`) and benchmarked on Phase 3A `dev` and `held_out` via `evaluation/phase_3r/benchmark_neural_embeddings.py`:
- **`BAAI/bge-small-en-v1.5`** (CLS pooling, `th=0.80`): Dev F1 `0.9818` (`ARI=0.9810`), Held-out F1 `1.0000` (`ARI=1.0000`), `7.61 ms/art` median, `256.37 MB` disk (**Selected**).
- **`sentence-transformers/all-MiniLM-L6-v2`** (mean pooling, `th=0.55`): Dev F1 `0.9558`, Held-out F1 `1.0000`, `5.12 ms/art` median, `174.65 MB` disk.
- **`intfloat/e5-small-v2`** (`"passage: "` + mean pooling, `th=0.55`): Dev F1 `0.8852`, Held-out F1 `0.9796` (`ARI=0.7116`, over-merged).
