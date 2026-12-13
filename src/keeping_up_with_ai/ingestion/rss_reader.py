import email.utils
import logging
import urllib.request
import urllib.error
from datetime import datetime, timezone
from typing import Optional
import feedparser

logger = logging.getLogger(__name__)

USER_AGENT = "AI-News-Digest/2.0 (+https://github.com/AbhinavReddy118/keeping-up-with-ai)"


class FeedRateLimitError(RuntimeError):
    """Raised when a feed server returns HTTP 429 Too Many Requests."""

    def __init__(self, message: str, retry_after_seconds: Optional[int] = None):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class FeedPermanentError(RuntimeError):
    """Raised on permanent HTTP 4xx errors (e.g. 401, 403, 404, 410)."""


def _parse_retry_after(value: Optional[str]) -> Optional[int]:
    if not value:
        return None
    stripped = value.strip()
    if stripped.isdigit():
        return max(1, int(stripped))
    try:
        dt = email.utils.parsedate_to_datetime(stripped)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = int((dt - datetime.now(timezone.utc)).total_seconds())
        return max(1, delta)
    except Exception:
        return None

def parse_rss_content(content: str | bytes) -> list[dict]:
    """
    Parse raw RSS/Atom XML content and return structured entry dictionaries.
    
    Args:
        content: String or bytes containing XML feed data.

    Returns:
        List of dictionaries containing extracted fields for each entry.
    """
    feed = feedparser.parse(content)
    
    if feed.bozo and feed.bozo_exception:
        logger.warning(f"Feed parsing completed with warnings/bozo exception: {feed.bozo_exception}")

    entries = []
    for entry in feed.entries:
        parsed_entry = {
            "guid": entry.get("id") or entry.get("guid") or entry.get("link", ""),
            "title": entry.get("title", "").strip(),
            "link": entry.get("link", "").strip(),
            "summary": entry.get("summary") or entry.get("description", ""),
            "published_at": entry.get("published") or entry.get("updated", ""),
        }
        entries.append(parsed_entry)

    return entries


def fetch_rss_feed_conditional(
    feed_url: str,
    timeout: int = 10,
    etag: str | None = None,
    last_modified: str | None = None,
) -> tuple[list[dict], str | None, str | None, bool]:
    """
    Fetch an RSS/Atom feed conditionally using ETag and Last-Modified headers.

    Args:
        feed_url: Absolute HTTP/HTTPS URL of the RSS feed.
        timeout: Network request timeout in seconds (default: 10s).
        etag: Optional previously recorded ETag header value.
        last_modified: Optional previously recorded Last-Modified header value.

    Returns:
        tuple of (entries, new_etag, new_last_modified, not_modified):
            - entries: list of parsed entry dictionaries
            - new_etag: ETag string from response headers if provided
            - new_last_modified: Last-Modified string from response headers if provided
            - not_modified: True if HTTP 304 was returned, False otherwise

    Raises:
        ValueError: If feed_url is invalid or missing scheme.
        RuntimeError: If network request fails or times out.
    """
    if not (feed_url.startswith("http://") or feed_url.startswith("https://")):
        raise ValueError(f"Invalid feed URL scheme: '{feed_url}'. URL must start with http:// or https://")

    headers = {"User-Agent": USER_AGENT}
    if etag:
        headers["If-None-Match"] = etag
    if last_modified:
        headers["If-Modified-Since"] = last_modified

    req = urllib.request.Request(feed_url, headers=headers)

    try:
        logger.info(f"Fetching RSS feed from: {feed_url}")
        with urllib.request.urlopen(req, timeout=timeout) as response:
            xml_content = response.read()
            new_etag = response.headers.get("ETag")
            new_last_modified = response.headers.get("Last-Modified")
            entries = parse_rss_content(xml_content)
            return entries, new_etag, new_last_modified, False

    except urllib.error.HTTPError as e:
        if e.code == 304:
            logger.info(f"Feed '{feed_url}' not modified (HTTP 304).")
            return [], etag, last_modified, True

        if e.code == 429:
            retry_after = _parse_retry_after(e.headers.get("Retry-After") if e.headers else None)
            logger.warning(f"Rate limited (HTTP 429) fetching '{feed_url}' (Retry-After={retry_after}s)")
            raise FeedRateLimitError(
                f"HTTP 429 rate limited fetching feed: {e.reason}",
                retry_after_seconds=retry_after,
            ) from e

        if e.code in (401, 403, 404, 410):
            logger.error(f"Permanent HTTP error ({e.code}) while fetching feed '{feed_url}': {e.reason}")
            raise FeedPermanentError(f"HTTP {e.code} error fetching feed: {e.reason}") from e

        logger.error(f"HTTP error ({e.code}) while fetching feed '{feed_url}': {e.reason}")
        raise RuntimeError(f"HTTP {e.code} error fetching feed: {e.reason}") from e

    except urllib.error.URLError as e:
        logger.error(f"Network error while fetching feed '{feed_url}': {e.reason}")
        raise RuntimeError(f"Failed to reach feed server: {e.reason}") from e

    except TimeoutError as e:
        logger.error(f"Timeout ({timeout}s) exceeded while fetching feed '{feed_url}'")
        raise RuntimeError(f"Request timed out after {timeout} seconds") from e

    except Exception as e:
        logger.error(f"Unexpected error while fetching feed '{feed_url}': {str(e)}")
        raise RuntimeError(f"Unexpected feed fetching error: {str(e)}") from e


def fetch_rss_feed(feed_url: str, timeout: int = 10) -> list[dict]:
    """
    Fetch an RSS/Atom feed from a URL and return parsed entries.

    Args:
        feed_url: Absolute HTTP/HTTPS URL of the RSS feed.
        timeout: Network request timeout in seconds (default: 10s).

    Returns:
        List of entry dictionaries extracted from the feed.

    Raises:
        ValueError: If feed_url is invalid or missing scheme.
        RuntimeError: If network request fails or times out.
    """
    entries, _, _, _ = fetch_rss_feed_conditional(feed_url, timeout=timeout)
    return entries
