"""Telegram delivery module for ranked AI intelligence updates."""

import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

logger = logging.getLogger(__name__)


class TelegramDeliveryError(RuntimeError):
    """Raised when a Telegram delivery request cannot be completed."""


class TelegramDeliveryUncertainError(TelegramDeliveryError):
    """Raised when a Telegram request times out after potentially reaching the server."""


@dataclass(frozen=True)
class TelegramConfig:
    bot_token: str
    chat_id: str
    min_score: float = 0.0
    limit: int = 5
    enabled: bool = True

    @classmethod
    def from_env(cls) -> "TelegramConfig":
        import os

        enabled = os.getenv("TELEGRAM_ENABLED", "false").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        try:
            min_score = float(os.getenv("TELEGRAM_MIN_SCORE", "0.0"))
        except (ValueError, TypeError):
            min_score = 0.0
        try:
            limit = max(1, int(os.getenv("TELEGRAM_LIMIT", "5")))
        except (ValueError, TypeError):
            limit = 5
        return cls(
            bot_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
            chat_id=os.getenv("TELEGRAM_CHAT_ID", ""),
            min_score=min_score,
            limit=limit,
            enabled=enabled,
        )


def format_telegram_update(
    article: dict,
    position: int,
    total: int,
) -> str:
    """Create a compact Telegram message for one ranked article."""
    score = article.get("final_score")
    score_text = f"{float(score):.3f}" if score is not None else "n/a"
    title = str(article.get("title") or "Untitled article").replace("\n", " ")
    source = str(article.get("source") or "Unknown source")
    published = str(article.get("published_at") or "unknown date")
    link = str(article.get("link") or "")
    link_text = f"\n{link}" if link else ""
    text = (
        f"{position}/{total}. {title}\n"
        f"Source: {source} | Published: {published} | Score: {score_text}"
        f"{link_text}"
    )
    return text[:3900]


def send_telegram_message(
    bot_token: str,
    chat_id: str,
    text: str,
    timeout: float = 15.0,
) -> dict:
    """Send one message to Telegram and return the parsed API response."""
    if not bot_token or not chat_id:
        raise TelegramDeliveryError("Telegram bot token and chat id are required.")

    endpoint = (
        f"https://api.telegram.org/bot{urllib.parse.quote(bot_token, safe='')}"
        "/sendMessage"
    )
    payload = {
        "chat_id": chat_id,
        "text": text,
        "disable_web_page_preview": True,
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "AI-News-Digest/1.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response_text = response.read().decode("utf-8")
            parsed = json.loads(response_text)
    except urllib.error.HTTPError as exc:
        raise TelegramDeliveryError(
            f"Telegram returned HTTP {exc.code}: {exc.reason}"
        ) from None
    except TimeoutError:
        raise TelegramDeliveryUncertainError(
            "Telegram delivery outcome uncertain: request timed out"
        ) from None
    except urllib.error.URLError as exc:
        if isinstance(getattr(exc, "reason", None), TimeoutError) or "timed out" in str(exc).lower():
            raise TelegramDeliveryUncertainError(
                "Telegram delivery outcome uncertain: socket timed out"
            ) from None
        raise TelegramDeliveryError(
            f"Telegram delivery failed: {type(exc).__name__}"
        ) from None
    except json.JSONDecodeError as exc:
        raise TelegramDeliveryError(
            "Telegram returned a non-JSON response"
        ) from None

    if not isinstance(parsed, dict) or not parsed.get("ok"):
        description = (
            parsed.get("description", "Unknown error")
            if isinstance(parsed, dict)
            else "Unknown error"
        )
        raise TelegramDeliveryError(f"Telegram API error: {description}")

    return parsed


def is_article_delivered(
    article_id: int,
    channel: str = "telegram",
    conn=None,
    db_path=None,
) -> bool:
    """Check if an article has already been successfully delivered."""
    from keeping_up_with_ai.database.connection import get_connection

    should_close = False
    if conn is None:
        try:
            conn = get_connection(db_path)
            should_close = True
        except Exception:
            return False

    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT 1 FROM article_deliveries WHERE article_id = ? AND channel = ? AND status = 'sent'",
            (article_id, channel),
        )
        return cursor.fetchone() is not None
    except Exception:
        return False
    finally:
        if should_close:
            try:
                conn.close()
            except Exception:
                pass


def record_article_delivery(
    article_id: int,
    channel: str = "telegram",
    score: float | None = None,
    status: str = "sent",
    error_message: str | None = None,
    conn=None,
    db_path=None,
) -> None:
    """Record an article delivery attempt in the database."""
    from keeping_up_with_ai.database.connection import get_connection

    should_close = False
    if conn is None:
        try:
            conn = get_connection(db_path)
            should_close = True
        except Exception:
            return

    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO article_deliveries (article_id, channel, score, status, error_message, sent_at, updated_at)
            VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            ON CONFLICT(article_id) DO UPDATE SET
                status = excluded.status,
                score = excluded.score,
                error_message = excluded.error_message,
                sent_at = CURRENT_TIMESTAMP,
                updated_at = CURRENT_TIMESTAMP
            """,
            (article_id, channel, score, status, error_message),
        )
        conn.commit()
    except Exception:
        pass
    finally:
        if should_close:
            try:
                conn.close()
            except Exception:
                pass


def deliver_ranked_articles(
    ranked_articles: Sequence[dict],
    config: TelegramConfig,
    conn=None,
    db_path=None,
    deduplicate: bool = False,
) -> dict:
    """Deliver the highest-scoring articles and return per-message results."""
    if not config.enabled or not config.bot_token or not config.chat_id:
        if not config.enabled:
            reason = "Telegram disabled"
        elif not config.bot_token:
            reason = "missing TELEGRAM_BOT_TOKEN"
        else:
            reason = "missing TELEGRAM_CHAT_ID."
        return {
            "enabled": False,
            "reason": f"Telegram not configured: {reason}",
            "sent": 0,
            "failed": 0,
            "skipped": max(0, len(ranked_articles) - config.limit),
            "details": [],
        }

    candidates = []
    for article in ranked_articles:
        if float(article.get("final_score", 0.0)) < config.min_score:
            continue
        art_id = article.get("article_id")
        if deduplicate and art_id is not None:
            if is_article_delivered(art_id, channel="telegram", conn=conn, db_path=db_path):
                continue
        candidates.append(article)

    selected = candidates[: config.limit]
    details = []
    sent = 0
    failed = 0

    for index, article in enumerate(selected, start=1):
        message = format_telegram_update(
            article,
            position=index,
            total=len(selected),
        )
        art_id = article.get("article_id")
        score_val = float(article.get("final_score", 0.0))
        try:
            response = send_telegram_message(
                config.bot_token,
                config.chat_id,
                message,
            )
            details.append({"ok": True, "article_id": art_id})
            sent += 1
            if art_id is not None:
                record_article_delivery(
                    art_id,
                    channel="telegram",
                    score=score_val,
                    status="sent",
                    conn=conn,
                    db_path=db_path,
                )
        except TelegramDeliveryError as exc:
            details.append(
                {
                    "ok": False,
                    "error": str(exc),
                    "article_id": art_id,
                }
            )
            failed += 1
            if art_id is not None:
                record_article_delivery(
                    art_id,
                    channel="telegram",
                    score=score_val,
                    status="failed",
                    conn=conn,
                    db_path=db_path,
                )

    return {
        "enabled": True,
        "sent": sent,
        "failed": failed,
        "skipped": max(0, len(ranked_articles) - len(selected)),
        "details": details,
    }


def send_notification_for_article(
    article_id: int,
    config: Optional[TelegramConfig] = None,
    conn: Any = None,
    db_path: Any = None,
    mark_skipped_if_disabled: bool = False,
) -> Dict[str, Any]:
    """
    Deliver a single analyzed article to Telegram with strict qualification checks.

    Validates:
    - Article ID is a positive integer
    - Article exists in database
    - Pipeline stage == 'ANALYZED'
    - Analysis status == 'completed'
    - Article has not already been successfully delivered ('sent')
    - TELEGRAM_ENABLED is True and credentials are present
    - Final score meets or exceeds TELEGRAM_MIN_SCORE

    Updates pipeline state and article_deliveries consistently with production semantics.
    Never mutates or processes any other article.
    """
    from keeping_up_with_ai.database.connection import get_connection
    from keeping_up_with_ai.ranking.scorer import score_article

    if not isinstance(article_id, int) or article_id <= 0:
        return {
            "ok": False,
            "status": "rejected",
            "reason": f"Invalid article_id: {article_id}. Must be a positive integer.",
            "article_id": article_id,
            "delivered": False,
        }

    if config is None:
        config = TelegramConfig.from_env()

    should_close = False
    if conn is None:
        conn = get_connection(db_path)
        should_close = True

    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT a.id, a.title, a.source, a.published_at, a.link,
                   p.stage, p.notification_attempts,
                   an.status as analysis_status, an.relevance_score, an.novelty,
                   an.confidence, an.event_type, an.summary
            FROM articles a
            LEFT JOIN article_pipeline_state p ON a.id = p.article_id
            LEFT JOIN article_analysis an ON a.id = an.article_id
            WHERE a.id = ?
            """,
            (article_id,),
        )
        row = cursor.fetchone()

        # 1. Verify article exists
        if not row:
            return {
                "ok": False,
                "status": "rejected",
                "reason": f"Article {article_id} does not exist",
                "article_id": article_id,
                "delivered": False,
            }

        data = dict(row)

        # 2. Verify pipeline stage is eligible for delivery ('ANALYZED' or retryable 'DELIVERY_FAILED')
        current_stage = data.get("stage")
        if current_stage not in {"ANALYZED", "DELIVERY_FAILED"}:
            return {
                "ok": False,
                "status": "rejected",
                "reason": f"Article {article_id} in stage '{current_stage}', expected 'ANALYZED'",
                "article_id": article_id,
                "stage": current_stage,
                "delivered": False,
            }

        # 3. Verify analysis status == 'completed'
        analysis_status = data.get("analysis_status")
        if analysis_status != "completed":
            return {
                "ok": False,
                "status": "rejected",
                "reason": f"Article {article_id} analysis status is '{analysis_status}', expected 'completed'",
                "article_id": article_id,
                "analysis_status": analysis_status,
                "delivered": False,
            }

        # 4. Verify not already successfully delivered
        if is_article_delivered(article_id, channel="telegram", conn=conn, db_path=db_path):
            cursor.execute(
                "UPDATE article_pipeline_state SET stage = 'NOTIFIED', updated_at = CURRENT_TIMESTAMP WHERE article_id = ?",
                (article_id,),
            )
            conn.commit()
            return {
                "ok": False,
                "status": "rejected",
                "reason": f"Article {article_id} has already been delivered via telegram",
                "article_id": article_id,
                "delivered": False,
            }

        # 5. Compute deterministic score
        scoring_payload = {
            "article_id": article_id,
            "title": data.get("title") or "",
            "source": data.get("source") or "",
            "published_at": data.get("published_at"),
            "relevance_score": data.get("relevance_score"),
            "novelty": data.get("novelty"),
            "confidence": data.get("confidence") if data.get("confidence") is not None else 1.0,
            "event_type": data.get("event_type"),
            "status": "completed",
        }
        ranked = score_article(scoring_payload)
        final_score = ranked.final_score if ranked else 0.0

        # 6. Check Telegram configuration
        if not config.enabled or not config.bot_token or not config.chat_id:
            reason = "Telegram disabled" if not config.enabled else "Telegram credentials missing"
            if mark_skipped_if_disabled:
                cursor.execute(
                    "UPDATE article_pipeline_state SET stage = 'DELIVERY_DISABLED', updated_at = CURRENT_TIMESTAMP WHERE article_id = ?",
                    (article_id,),
                )
                record_article_delivery(
                    article_id,
                    channel="telegram",
                    score=final_score,
                    status="disabled",
                    error_message=reason,
                    conn=conn,
                    db_path=db_path,
                )
                conn.commit()
            return {
                "ok": False,
                "status": "disabled",
                "reason": f"Telegram delivery is disabled or not configured: {reason}",
                "article_id": article_id,
                "score": final_score,
                "delivered": False,
            }

        # 7. Respect TELEGRAM_MIN_SCORE
        if final_score < config.min_score:
            logger.debug(
                "[TELEGRAM] Article %d score (%.3f) below threshold (%.2f); skipping",
                article_id,
                final_score,
                config.min_score,
            )
            cursor.execute(
                "UPDATE article_pipeline_state SET stage = 'DELIVERY_SKIPPED', updated_at = CURRENT_TIMESTAMP WHERE article_id = ?",
                (article_id,),
            )
            record_article_delivery(
                article_id,
                channel="telegram",
                score=final_score,
                status="skipped",
                error_message=f"Score {final_score:.3f} below min_score {config.min_score:.2f}",
                conn=conn,
                db_path=db_path,
            )
            conn.commit()
            return {
                "ok": False,
                "status": "skipped",
                "reason": f"Article {article_id} score ({final_score:.3f}) below threshold ({config.min_score:.2f})",
                "article_id": article_id,
                "score": final_score,
                "delivered": False,
            }

        # 8. Format and send message
        message = format_telegram_update(
            {**data, "final_score": final_score},
            position=1,
            total=1,
        )
        try:
            send_telegram_message(config.bot_token, config.chat_id, message)
            logger.info("[ARTICLE %d] notification sent", article_id)
            cursor.execute(
                "UPDATE article_pipeline_state SET stage = 'NOTIFIED', last_error = NULL, error_type = NULL, updated_at = CURRENT_TIMESTAMP WHERE article_id = ?",
                (article_id,),
            )
            record_article_delivery(
                article_id,
                channel="telegram",
                score=final_score,
                status="sent",
                conn=conn,
                db_path=db_path,
            )
            conn.commit()
            return {
                "ok": True,
                "status": "sent",
                "article_id": article_id,
                "score": final_score,
                "delivered": True,
            }
        except TelegramDeliveryUncertainError as unc_err:
            logger.error("[TELEGRAM] uncertain outcome for article %d: %s", article_id, str(unc_err))
            cursor.execute(
                """
                UPDATE article_pipeline_state SET
                    stage = 'DELIVERY_UNCERTAIN',
                    notification_attempts = notification_attempts + 1,
                    last_error = ?,
                    error_type = 'TelegramDeliveryUncertainError',
                    updated_at = CURRENT_TIMESTAMP
                WHERE article_id = ?
                """,
                (str(unc_err), article_id),
            )
            record_article_delivery(
                article_id,
                channel="telegram",
                score=final_score,
                status="uncertain",
                error_message=str(unc_err),
                conn=conn,
                db_path=db_path,
            )
            conn.commit()
            return {
                "ok": False,
                "status": "uncertain",
                "error": str(unc_err),
                "article_id": article_id,
                "score": final_score,
                "delivered": False,
            }
        except TelegramDeliveryError as tele_err:
            logger.error("[TELEGRAM] failed for article %d: %s", article_id, str(tele_err))
            cursor.execute(
                """
                UPDATE article_pipeline_state SET
                    stage = 'DELIVERY_FAILED',
                    notification_attempts = notification_attempts + 1,
                    last_error = ?,
                    error_type = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE article_id = ?
                """,
                (str(tele_err), tele_err.__class__.__name__, article_id),
            )
            record_article_delivery(
                article_id,
                channel="telegram",
                score=final_score,
                status="failed",
                error_message=str(tele_err),
                conn=conn,
                db_path=db_path,
            )
            conn.commit()
            return {
                "ok": False,
                "status": "failed",
                "error": str(tele_err),
                "article_id": article_id,
                "score": final_score,
                "delivered": False,
            }
    finally:
        if should_close:
            try:
                conn.close()
            except Exception:
                pass


def format_event_digest(events: Sequence[dict[str, Any]], max_items: int = 5) -> str:
    """Format ranked events into a single consolidated Telegram digest message."""
    items = list(events)[: max(1, int(max_items))]
    lines = [f"AI Intelligence Event Digest ({len(items)} developments)", ""]
    for idx, ev in enumerate(items, start=1):
        title = str(ev.get("event_title") or "Untitled event").replace("\n", " ").strip()
        score = float(ev.get("effective_score") or ev.get("importance_score") or 0.0)
        src_cnt = int(ev.get("source_count") or 1)
        summary = str(ev.get("summary") or "").replace("\n", " ").strip()[:240]
        links = [str(u) for u in (ev.get("source_links") or []) if u][:2]
        lines.append(f"{idx}. {title} (Importance: {score:.2f} | Sources: {src_cnt})")
        if summary:
            lines.append(f"   {summary}")
        for u in links:
            lines.append(f"   - {u}")
        lines.append("")
    return "\n".join(lines).strip()[:3900]


def deliver_event_digest(
    *,
    config: Optional[TelegramConfig] = None,
    db_path: Any = None,
) -> dict[str, Any]:
    """
    Deliver a single consolidated Telegram digest for top undelivered analyzed events
    meeting `UserPreferences.min_importance_score`. Respects `TELEGRAM_ENABLED=false`
    and records idempotent `event_deliveries` state.
    """
    from keeping_up_with_ai.config.preferences import compute_topic_boost, get_user_preferences
    from keeping_up_with_ai.database.connection import db_session

    cfg = config or TelegramConfig.from_env()
    prefs = get_user_preferences(db_path=db_path)

    with db_session(db_path, readonly=True) as conn:
        rows = conn.execute(
            """
            SELECT e.id as event_id, e.event_title, e.source_count, e.last_seen_at,
                   ea.summary, ea.topics_json, ea.importance_score
            FROM events e
            JOIN event_analysis ea ON e.id = ea.event_id
            LEFT JOIN event_deliveries ed ON e.id = ed.event_id AND ed.channel = 'telegram' AND ed.status = 'sent'
            WHERE ea.status = 'completed'
              AND COALESCE(e.status, 'active') != 'archived'
              AND ed.id IS NULL
            ORDER BY ea.importance_score DESC, e.id DESC
            """
        ).fetchall()
        candidates = []
        for r in rows:
            d = dict(r)
            topics = json.loads(d.get("topics_json") or "[]")
            boost = compute_topic_boost(topics, prefs.preferred_topics)
            eff_score = min(1.0, round(float(d["importance_score"]) + boost, 4))
            if eff_score < max(prefs.min_importance_score, cfg.min_score):
                continue
            links = [
                lr["link"]
                for lr in conn.execute(
                    """
                    SELECT a.link FROM event_articles ea2
                    JOIN articles a ON ea2.article_id = a.id
                    WHERE ea2.event_id = ?
                    ORDER BY a.id ASC LIMIT 2
                    """,
                    (d["event_id"],),
                ).fetchall()
            ]
            d["effective_score"] = eff_score
            d["source_links"] = links
            candidates.append(d)

    candidates.sort(key=lambda x: (-x["effective_score"], -x["event_id"]))
    selected = candidates[: min(prefs.digest_max_events, cfg.limit)]
    if not selected:
        return {"status": "empty", "count": 0, "delivered": False}

    digest_text = format_event_digest(selected, max_items=len(selected))

    if not cfg.enabled or not prefs.digest_enabled:
        with db_session(db_path) as conn:
            for ev in selected:
                conn.execute(
                    """
                    INSERT INTO event_deliveries (event_id, channel, score, status, message_preview)
                    VALUES (?, 'telegram', ?, 'disabled', ?)
                    ON CONFLICT(event_id, channel) DO UPDATE SET
                        score = excluded.score,
                        status = 'disabled',
                        message_preview = excluded.message_preview
                    """,
                    (ev["event_id"], ev["effective_score"], digest_text[:300]),
                )
        return {"status": "disabled", "count": len(selected), "delivered": False, "preview": digest_text}

    try:
        send_telegram_message(cfg.bot_token, cfg.chat_id, digest_text)
        with db_session(db_path) as conn:
            for ev in selected:
                conn.execute(
                    """
                    INSERT INTO event_deliveries (event_id, channel, score, status, message_preview, sent_at)
                    VALUES (?, 'telegram', ?, 'sent', ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(event_id, channel) DO UPDATE SET
                        score = excluded.score,
                        status = 'sent',
                        message_preview = excluded.message_preview,
                        sent_at = CURRENT_TIMESTAMP
                    """,
                    (ev["event_id"], ev["effective_score"], digest_text[:300]),
                )
        return {"status": "sent", "count": len(selected), "delivered": True, "preview": digest_text}
    except TelegramDeliveryUncertainError as exc:
        with db_session(db_path) as conn:
            for ev in selected:
                conn.execute(
                    """
                    INSERT INTO event_deliveries (event_id, channel, score, status, error_message)
                    VALUES (?, 'telegram', ?, 'uncertain', ?)
                    ON CONFLICT(event_id, channel) DO UPDATE SET
                        status = 'uncertain', error_message = excluded.error_message
                    """,
                    (ev["event_id"], ev["effective_score"], str(exc)),
                )
        return {"status": "uncertain", "count": len(selected), "delivered": False, "error": str(exc)}
    except TelegramDeliveryError as exc:
        with db_session(db_path) as conn:
            for ev in selected:
                conn.execute(
                    """
                    INSERT INTO event_deliveries (event_id, channel, score, status, error_message)
                    VALUES (?, 'telegram', ?, 'failed', ?)
                    ON CONFLICT(event_id, channel) DO UPDATE SET
                        status = 'failed', error_message = excluded.error_message
                    """,
                    (ev["event_id"], ev["effective_score"], str(exc)),
                )
        return {"status": "failed", "count": len(selected), "delivered": False, "error": str(exc)}
