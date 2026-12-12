"""Database connection, storage, and retention utilities."""

from keeping_up_with_ai.database.connection import db_session, get_connection, init_db
from keeping_up_with_ai.database.migrations import apply_migrations, verify_database_integrity
from keeping_up_with_ai.database.retention import ARCHIVE_PATH, archive_stats, prune_articles
from keeping_up_with_ai.database.storage import (
    get_all_articles,
    get_article_by_id,
    get_article_by_link,
    save_article,
    save_articles,
    update_article_enrichment,
)

__all__ = [
    "ARCHIVE_PATH",
    "archive_stats",
    "get_all_articles",
    "get_article_by_id",
    "get_article_by_link",
    "get_connection",
    "init_db",
    "prune_articles",
    "save_article",
    "save_articles",
    "update_article_enrichment",
]
