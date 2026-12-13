# Phase 3B Relevance Classification Dataset

## Purpose
Evaluates lightweight relevance classification, confidence calibration, importance scoring, and selective LLM inference policies without leaking held-out examples into training or calibration.

## Schema (`datasets/articles.jsonl`)
Each line is a JSON object with:
- `id` (`str`): Stable article identifier (`p3b_0001` .. `p3b_0360`)
- `title` (`str`): Article title
- `summary` (`str`): RSS summary / abstract
- `enriched_excerpt` (`str`): Short excerpt simulating enriched body text
- `source` (`str`): Source display name
- `source_category` (`str`): `official_ai_lab`, `open_source_ai`, `academic_research`, `industry_news`, `developer_community`, `general_tech`
- `published_at` (`str`): UTC ISO-8601 timestamp
- `event_group_id` (`str`): Ground-truth event identifier (disjoint across splits)
- `granular_relevance` (`str`): `HIGHLY_RELEVANT`, `RELEVANT`, `BORDERLINE`, or `IRRELEVANT`
- `binary_relevant` (`int`): `1` (`HIGHLY_RELEVANT` / `RELEVANT`) or `0` (`BORDERLINE` / `IRRELEVANT`)
- `importance_label` (`str`): `HIGH`, `MEDIUM`, or `LOW`
- `categories` (`list[str]`): Topic taxonomy labels
- `label_provenance` (`str`): `curated_synthetic_v1`
- `is_uncertain_review_sample` (`bool`): Flags 15 borderline / buzzword-trapped examples for manual review
- `split` (`str`): `train`, `validation`, or `test`

## Labeling Rubric
- **HIGHLY_RELEVANT / HIGH**: Primary model releases, open-weights releases, inference/kernel breakthroughs, frontier safety evaluations, core AI research.
- **RELEVANT / MEDIUM-HIGH**: Production AI engineering, RAG, agent sandboxing, developer tooling, contamination-resistant benchmarks, major AI regulation.
- **BORDERLINE / LOW**: Beginner tutorials, generic startup funding/press releases, purely theoretical non-ML papers.
- **IRRELEVANT / LOW**: Promotional webinars/clickbait using AI buzzwords ("AI-powered toaster", "ChatGPT prompts for real estate"), and unrelated software/hardware news.

## Partitions & Limitations
- **Event-disjoint & chronological**: `train` (`216`, 60%), `validation` (`72`, 20%), `test` (`72`, 20%).
- **Provenance limitation**: All 360 examples are `curated_synthetic_v1` (constructed for reproducible offline evaluation, not independent human production annotations). Production calibration should be re-verified on real human-reviewed logs before enabling automatic LLM suppression.
