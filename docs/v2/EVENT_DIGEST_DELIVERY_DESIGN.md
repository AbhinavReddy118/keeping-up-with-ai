# Event Digest Delivery Design

## 1. Mutual-Exclusion Delivery Modes (`TELEGRAM_DELIVERY_MODE`)
Configured via `.env` (`TELEGRAM_ENABLED=false` safe default):
- `disabled`: Zero external messages; records `disabled` state.
- `article`: Legacy article-by-article delivery (`deliver_pending_notifications`).
- `event_digest`: Consolidated event digest (`deliver_event_digest`), scheduled via `EVENT_DIGEST_INTERVAL_MINUTES` (default `60`).

## 2. Idempotency & Uncertainty Handling
- `event_deliveries` enforces `UNIQUE(event_id, channel)`. Already-`sent` events are excluded from future digests.
- Timeouts (`TelegramDeliveryUncertainError`) record `status='uncertain'` without automatic resending, preventing duplicate spam.
- Respects `UserPreferences.digest_enabled`, `preferred_topics`, `min_importance_score`, and `digest_max_events`.
