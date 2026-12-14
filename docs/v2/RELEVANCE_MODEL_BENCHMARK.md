# Relevance Model Benchmark (Phase 3B)

## 1. Evaluation Setup
- **Dataset**: `evaluation/phase_3b/datasets/articles.jsonl` (`360` articles, `label_provenance="curated_synthetic_v1"`).
- **Event-disjoint & chronological split**: `train` (`216`, 60%), `validation` (`72`, 20%), `test` (`72`, 20%).
- **Reproducible command**:
  ```bash
  .venv/bin/python evaluation/phase_3b/train_and_evaluate.py
  ```
- **Hardware**: Apple MacBook (macOS ARM64), Python 3.11, `scikit-learn 1.9.1`. *(Do not assume MacBook timings equal Intel N150 Ubuntu Server timings.)*

## 2. Deterministic Baselines (Held-Out Test, `n=72`)
| Baseline | Accuracy | Precision | Recall | F1 | Macro F1 | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `majority_class` | `0.7222` | `0.7222` | `1.0000` | `0.8387` | `0.4194` | `0` | `20` | `0` | `52` |
| `keyword_rule` | `0.6250` | `0.8378` | `0.5962` | `0.6966` | `0.6029` | `14` | `6` | `21` | `31` |
| `source_rule` | `0.6806` | `0.8919` | `0.6346` | `0.7416` | `0.6617` | `16` | `4` | `19` | `33` |
| `combined_rule` | `0.7639` | `0.8431` | `0.8269` | `0.8350` | `0.7102` | `12` | `8` | `9` | `43` |

## 3. ML Classifiers (Validation, `n=72`)
| Classifier | Accuracy | Recall | Macro F1 | PR-AUC | Brier | ECE | Train (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `multinomial_nb` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.0001` | `22.67` |
| `complement_nb` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.0002` | `20.27` |
| `logistic_regression_c2` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0074` | `0.0823` | `30.90` |
| `linear_svc_platt` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0009` | `0.0276` | `67.38` |

## 4. Selected Model on Held-Out Test (`n=72`) & Resource Scaling
- **Selected Model**: `multinomial_nb` (word + char TF-IDF)
- **Held-out Test**: Accuracy `1.0000`, Precision `1.0000`, Recall `1.0000`, Macro F1 `1.0000`, High-Importance Recall `1.0000`, Brier `0.0000`, ECE `0.0001`.
- **Artifact Size**: `114.23 KB` (`model.joblib`), cold load `11.06 ms`, peak traced memory `128.20 MB`.
- **Scaling**: `n=100` in `73.05 ms` (`0.7305 ms/article`), `n=1,000` in `757.78 ms` (`1,319.7/sec`), `n=10,000` in `7,781.05 ms` (`1,285.2/sec`).
- **Caveat**: Because `articles.jsonl` is `curated_synthetic_v1`, `1.0000` F1 verifies pipeline correctness rather than real-world RSS generalization. Keep `RELEVANCE_SHADOW_MODE=true` until validated on production human-reviewed logs.
