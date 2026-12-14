# Real-World ML Evaluation (Phase 3R)

## 1. Real-World Dataset Composition & Provenance
- **Source:** `evaluation/phase_3r/datasets/real_relevance_articles.jsonl` (`219` unique articles collected from 10 live public RSS/Atom feeds via `collect_real_world_dataset.py`; titles, canonical URLs, timestamps, and <=350-char summaries only — no full copyrighted bodies).
- **Sources covered:** `OpenAI News` (35), `Google DeepMind Blog` (35), `Google Research Blog` (35), `Hugging Face Blog` (35), `TechCrunch AI` (20), `Hacker News AI` (19), `Microsoft Research` (10), `Ollama Releases` (10), `Hugging Face Transformers Releases` (10), `MIT Tech Review AI` (10).
- **Label Provenance (`heuristic_bootstrap_needs_review`):** Bootstrapped via keyword + promotional rules (`123` relevant, `96` non-relevant). These are **NOT** human ground-truth labels; `evaluation/phase_3r/datasets/manual_review_batch.jsonl` exports `25` disagreement/uncertain articles for manual user review.

## 2. Why Phase 3B Synthetic Scores Were `1.0000` vs. Real-World Performance
- On Phase 3B synthetic `test` (`n=72`, `curated_synthetic_v1`), `multinomial_nb` achieved `1.0000` Macro F1 because the 16 template families were linearly separable in word/char TF-IDF space.
- Evaluating that **same synthetic-trained model** on the `219` real RSS articles yielded:
  - **Accuracy:** `0.5297`, **Precision:** `0.5625`, **Recall:** `0.7317`, **Macro F1:** `0.4858`, **PR-AUC:** `0.5853`, **Brier:** `0.3435`, **ECE:** `0.3064` (`TN=26, FP=70, FN=33, TP=90`).
  - **Example misses (`FN`):** `"Introducing GPT-6.3 Astra"` (`prob=0.4289`), `"How Mozilla used GPT-6 Cyber to find 146 Firefox bugs"` (`prob=0.2874`) — unseen model names outside synthetic templates.
  - **Example false alarms (`FP`):** `"Investing in San Francisco"` (`prob=0.7977`), `"Additional privacy information for Australian users"` (`prob=0.7996`).

## 3. Real-World Bootstrap Training Comparison (`train=131`, `val=44`, `test=44`)
| Model | Val Macro F1 | Test Accuracy | Test Precision | Test Recall | Test Macro F1 | Test PR-AUC | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| `multinomial_nb` | `0.4500` | `0.8636` | `0.8889` | `0.9412` | `0.7905` | `0.9754` | `0.1113` |
| `logistic_regression_c2` | `0.5832` | `0.8864` | `0.9143` | `0.9412` | `0.8322` | `0.9815` | `0.1288` |
| `linear_svc_platt` | `0.5662` | **`0.9091`** | **`0.9412`** | **`0.9412`** | **`0.8706`** | **`0.9891`** | **`0.1014`** |

*(Caveat: `heuristic_bootstrap_needs_review` labels align with keyword rules by construction, so `RELEVANCE_SHADOW_MODE=true` must remain active until human review of `manual_review_batch.jsonl` is complete.)*

## 4. Phase 3C Corrected Interpretation & Provisional Review Findings
- Inspecting the 25-article targeted disagreement batch (`evaluation/phase_3c/datasets/provisional_reviewed_batch.jsonl`, `review_provenance="ai_assisted_headline_review_pending_human"`) yielded `21` `RELEVANT`, `4` `UNCERTAIN`, `0` `IRRELEVANT`.
- **13 of the 25 articles** were marked `heuristic_relevant=0` by the keyword heuristic despite being provisionally `RELEVANT` (e.g., applied cryptography, biomedical AI, scientific citation verification, large-scale coding agent deployment).
- Therefore, the `0.8706` Macro F1 reported for `linear_svc_platt` measures **agreement with weak heuristic labels**, NOT human-validated production accuracy.
- Runtime default remains `RELEVANCE_CLASSIFIER_PROVIDER=mock` and `RELEVANCE_CLASSIFICATION_ENABLED=false` with `RELEVANCE_SHADOW_MODE=true`.
