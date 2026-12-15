"""
SQLite Article Storage & Repository Layer.
Handles article persistence, retrieval, and duplicate URL handling.
"""

import sqlite3
import logging
from keeping_up_with_ai.database.connection import get_connection
from keeping_up_with_ai.processing.canonicalization import canonicalize_url
from keeping_up_with_ai.processing.fingerprinting import (
    compute_content_fingerprint,
    compute_title_fingerprint,
)

logger = logging.getLogger(__name__)


def save_article(article: dict, conn: sqlite3.Connection = None) -> bool:
    """
    Insert a normalized Article dictionary into the SQLite database.
    
    Args:
        article: Normalized article dictionary containing title, link, summary, source, published_at, raw_content.
        conn: Optional active sqlite3.Connection. If None, a new connection is created.

    Returns:
        bool: True if the article was newly inserted, False if skipped due to duplicate URL link.

    Raises:
        ValueError: If article dictionary is missing required fields.
    """
    required_fields = {"title", "link", "source"}
    if not isinstance(article, dict) or not required_fields.issubset(article.keys()):
        missing = required_fields - set(article.keys()) if isinstance(article, dict) else required_fields
        raise ValueError(f"Article dictionary missing required fields: {sorted(missing)}")

    c_url = article.get("canonical_url") or canonicalize_url(article["link"]) or article["link"]
    t_fp = article.get("title_fingerprint") or compute_title_fingerprint(article["title"]) or None
    c_fp = article.get("content_fingerprint")
    if c_fp is None:
        c_fp = compute_content_fingerprint(article["title"], article.get("summary")) or None

    base_payload = {
        "title": article["title"],
        "link": article["link"],
        "summary": article.get("summary"),
        "source": article["source"],
        "published_at": article.get("published_at"),
        "raw_content": article.get("raw_content", "{}"),
    }
    ext_payload = {
        "canonical_url": c_url,
        "source_entry_id": article.get("source_entry_id") or article.get("guid"),
        "content_fingerprint": c_fp,
        "title_fingerprint": t_fp,
        "quality_status": article.get("quality_status", "accepted"),
        "quality_reason": article.get("quality_reason"),
    }

    should_close = False
    if conn is None:
        conn = get_connection()
        should_close = True

    try:
        cursor = conn.cursor()
        cols_in_db = {r[1] for r in cursor.execute("PRAGMA table_info(articles)").fetchall()}
        payload = dict(base_payload)
        for k, v in ext_payload.items():
            if k in cols_in_db:
                payload[k] = v

        col_names = ", ".join(payload.keys())
        placeholders = ", ".join(f":{k}" for k in payload.keys())
        query = f"INSERT OR IGNORE INTO articles ({col_names}) VALUES ({placeholders})"
        cursor.execute(query, payload)
        inserted = cursor.rowcount > 0

        if should_close:
            conn.commit()

        if inserted:
            logger.debug(f"Inserted new article: {article['link']}")
        else:
            logger.debug(f"Skipped duplicate article link: {article['link']}")

        return inserted
    finally:
        if should_close:
            conn.close()


def record_duplicate_relation(
    *,
    duplicate_of_article_id: int,
    match_type: str,
    similarity_score: float | None = None,
    article_id: int | None = None,
    source: str | None = None,
    candidate_link: str | None = None,
    candidate_title: str | None = None,
    suppressed: bool = True,
    conn: sqlite3.Connection = None,
) -> None:
    """Persist a duplicate or shadow near-duplicate relationship for auditability."""
    should_close = False
    if conn is None:
        conn = get_connection()
        should_close = True
    try:
        conn.execute(
            """
            INSERT INTO duplicate_relations (
                article_id, duplicate_of_article_id, match_type, similarity_score,
                source, candidate_link, candidate_title, suppressed
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                article_id,
                duplicate_of_article_id,
                match_type,
                similarity_score,
                source,
                candidate_link,
                candidate_title,
                1 if suppressed else 0,
            ),
        )
        if should_close:
            conn.commit()
    finally:
        if should_close:
            conn.close()


def save_articles(articles: list[dict], conn: sqlite3.Connection = None) -> dict:
    """
    Batch insert a list of normalized Article dictionaries.

    Args:
        articles: List of normalized article dictionaries.
        conn: Optional active sqlite3.Connection.

    Returns:
        dict: Summary of operation results e.g. {"inserted": int, "duplicates": int, "total": int}.
    """
    if not isinstance(articles, list):
        raise ValueError("articles must be a list of article dictionaries")

    should_close = False
    if conn is None:
        conn = get_connection()
        should_close = True

    inserted_count = 0
    duplicate_count = 0

    try:
        with conn:  # Manage transaction block
            for article in articles:
                if save_article(article, conn=conn):
                    inserted_count += 1
                else:
                    duplicate_count += 1

        return {
            "inserted": inserted_count,
            "duplicates": duplicate_count,
            "total": len(articles),
        }
    finally:
        if should_close:
            conn.close()


def get_article_by_link(link: str, conn: sqlite3.Connection = None) -> dict | None:
    """
    Retrieve an article by its exact URL link.

    Args:
        link: Article URL link.
        conn: Optional active sqlite3.Connection.

    Returns:
        dict representation of the database record or None if not found.
    """
    query = "SELECT * FROM articles WHERE link = ?"

    should_close = False
    if conn is None:
        conn = get_connection()
        should_close = True

    try:
        cursor = conn.cursor()
        cursor.execute(query, (link,))
        row = cursor.fetchone()
        return dict(row) if row else None
    finally:
        if should_close:
            conn.close()


def get_article_by_id(article_id: int, conn: sqlite3.Connection = None) -> dict | None:
    """
    Retrieve an article by its primary key ID.

    Args:
        article_id: Article primary key ID.
        conn: Optional active sqlite3.Connection.

    Returns:
        dict representation of the database record or None if not found.
    """
    query = "SELECT * FROM articles WHERE id = ?"

    should_close = False
    if conn is None:
        conn = get_connection()
        should_close = True

    try:
        cursor = conn.cursor()
        cursor.execute(query, (article_id,))
        row = cursor.fetchone()
        return dict(row) if row else None
    finally:
        if should_close:
            conn.close()


def update_article_enrichment(
    article_id: int,
    content: str | None,
    status: str,
    error: str | None = None,
    conn: sqlite3.Connection = None,
) -> bool:
    """
    Update the enrichment fields for an article.

    Args:
        article_id: Article primary key ID.
        content: Extracted article text (or None if unavailable/failed).
        status: Enrichment status ('enriched', 'not_needed', 'failed', 'pending').
        error: Error message if enrichment failed.
        conn: Optional active sqlite3.Connection.

    Returns:
        bool: True if article record was updated, False otherwise.
    """
    query = """
        UPDATE articles
        SET content = :content,
            enrichment_status = :status,
            enrichment_error = :error,
            enriched_at = CURRENT_TIMESTAMP
        WHERE id = :article_id
    """
    payload = {
        "article_id": article_id,
        "content": content,
        "status": status,
        "error": error,
    }

    should_close = False
    if conn is None:
        conn = get_connection()
        should_close = True

    try:
        cursor = conn.cursor()
        cols_in_db = {r[1] for r in cursor.execute("PRAGMA table_info(articles)").fetchall()}
        if "content_fingerprint" in cols_in_db and content:
            row = cursor.execute("SELECT title FROM articles WHERE id = ?", (article_id,)).fetchone()
            title_val = row["title"] if row else ""
            new_fp = compute_content_fingerprint(title_val, content) or None
            if new_fp:
                query = """
                    UPDATE articles
                    SET content = :content,
                        enrichment_status = :status,
                        enrichment_error = :error,
                        content_fingerprint = :content_fingerprint,
                        enriched_at = CURRENT_TIMESTAMP
                    WHERE id = :article_id
                """
                payload["content_fingerprint"] = new_fp
        cursor.execute(query, payload)
        if content and cursor.rowcount > 0:
            try:
                from keeping_up_with_ai.events.jobs import invalidate_events_for_article

                invalidate_events_for_article(article_id, conn=conn)
            except Exception:
                pass
        conn.commit()
        updated = cursor.rowcount > 0
        return updated
    finally:
        if should_close:
            conn.close()


def get_all_articles(limit: int = 100, conn: sqlite3.Connection = None) -> list[dict]:
    """
    Retrieve all stored articles ordered by ID descending.

    Args:
        limit: Maximum number of records to return.
        conn: Optional active sqlite3.Connection.

    Returns:
        List of article dictionary records.
    """
    query = "SELECT * FROM articles ORDER BY id DESC LIMIT ?"

    should_close = False
    if conn is None:
        conn = get_connection()
        should_close = True

    try:
        cursor = conn.cursor()
        cursor.execute(query, (limit,))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    finally:
        if should_close:
            conn.close()
