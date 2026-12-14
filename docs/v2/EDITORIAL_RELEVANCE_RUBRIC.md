# Editorial Relevance and Importance Rubric

## 1. Core Separation of Concerns
- **Relevance**: Does this item belong in an AI engineering, research, safety, infrastructure, or applied AI intelligence system?
- **Importance**: How consequential, novel, or technically significant is the development? *(An article can be `RELEVANT` + `LOW` importance, e.g., regional privacy notice or routine enterprise adoption.)*
- **Personalization**: User-specific topic weights applied downstream during ranking.

## 2. Relevance Labels
- **`RELEVANT`**: Foundation models, AI research, open-source weights, AI engineering, coding/tool agents, developer tools, RAG, inference optimization, benchmarks, AI safety/security, scientific AI, significant AI industry developments, or practical case studies.
- **`UNCERTAIN`**: Ambiguous headlines where the AI connection cannot be verified without inspecting the full body (e.g., corporate investment, human rights, generic vulnerability response). **Never convert `UNCERTAIN` into `IRRELEVANT` automatically.**
- **`IRRELEVANT`**: Promotional webinars/spam or unrelated non-AI tech/consumer news.

## 3. Importance Labels
- **`HIGH`**: Flagship model releases, major open-weights releases, notable inference/kernel breakthroughs, large-scale AI security/safety findings, major infrastructure partnerships, scientific AI breakthroughs.
- **`MEDIUM`**: Specialized developer tools, applied coding-agent case studies (claims treated as unverified unless evidence is cited), infrastructure resource studies, moderate industry collaborations.
- **`LOW`**: Regional governance/privacy notices, routine enterprise/public-sector adoption, minor announcements.

## 4. Provenance Rules
- `heuristic_bootstrap_needs_review`: Automated keyword/promo heuristic (weak supervision; known to miss valid AI articles without buzzwords).
- `ai_assisted_headline_review_pending_human`: Provisional AI-assisted review; `human_confirmed_label` remains `null` until confirmed by the project owner.
