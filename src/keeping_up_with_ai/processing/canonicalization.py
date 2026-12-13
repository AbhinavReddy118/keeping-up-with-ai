"""
Deterministic, idempotent URL canonicalization for Keeping Up With AI V2.

Rules:
1. Only `http` and `https` schemes are valid (scheme and host lowercased).
2. Default ports (`:80` for http, `:443` for https) are stripped.
3. HTTP and HTTPS are kept distinct (never coerced).
4. Subdomains are preserved (e.g. `blog.example.com` != `example.com`).
5. Percent-encoding in path is normalized (unreserved chars decoded, others uppercase-encoded).
6. Trailing slashes are stripped on non-root paths (`/post/` -> `/post`).
7. Recognized marketing/tracking query parameters are removed; meaningful query
   parameters are preserved and sorted deterministically.
8. Non-routing fragments (`#comments`, `#section`) are removed; hash-bang/SPA
   routes (`#!/...`, `#/...`) are preserved.
"""

from __future__ import annotations

import urllib.parse

SUPPORTED_SCHEMES = {"http", "https"}

TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "utm_id",
    "ref",
    "source",
    "fbclid",
    "gclid",
    "yclid",
    "igshid",
    "mc_cid",
    "mc_eid",
    "_hsenc",
    "_hsmi",
    "si",
    "rss",
    "feed",
}


def is_valid_http_url(url: str | None) -> bool:
    """Return True if `url` is a syntactically valid HTTP/HTTPS URL with a host."""
    if not url or not isinstance(url, str):
        return False
    stripped = url.strip()
    if not stripped:
        return False
    try:
        parsed = urllib.parse.urlsplit(stripped)
    except ValueError:
        return False
    return parsed.scheme.lower() in SUPPORTED_SCHEMES and bool(parsed.netloc.strip())


def canonicalize_url(url: str | None) -> str:
    """
    Deterministically canonicalize an HTTP/HTTPS URL.
    Guaranteed idempotent: `canonicalize_url(canonicalize_url(u)) == canonicalize_url(u)`.
    Returns empty string for empty/None inputs, or the stripped input if unparseable.
    """
    if not url or not isinstance(url, str):
        return ""

    stripped = url.strip()
    if not stripped:
        return ""

    try:
        parsed = urllib.parse.urlsplit(stripped)
    except ValueError:
        return stripped

    scheme = parsed.scheme.lower()
    if scheme not in SUPPORTED_SCHEMES or not parsed.netloc:
        return stripped

    # Normalize host & remove default port
    netloc = parsed.netloc.lower()
    if "@" in netloc:
        userinfo, hostport = netloc.rsplit("@", 1)
        prefix = f"{userinfo}@"
    else:
        hostport = netloc
        prefix = ""

    if ":" in hostport and not hostport.endswith("]"):
        host, port = hostport.rsplit(":", 1)
        if (scheme == "http" and port == "80") or (scheme == "https" and port == "443"):
            hostport = host
    netloc = f"{prefix}{hostport}"

    # Normalize path encoding and trailing slash
    raw_path = parsed.path or "/"
    decoded_path = urllib.parse.unquote(raw_path)
    norm_path = urllib.parse.quote(decoded_path, safe="/:@-._~!$&'()*+,;=")
    if norm_path != "/" and norm_path.endswith("/"):
        norm_path = norm_path[:-1]

    # Filter tracking params and sort remaining meaningful params deterministically
    q_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    filtered_q = [
        (k, v)
        for k, v in q_pairs
        if k.lower() not in TRACKING_PARAMS and not k.lower().startswith("utm_")
    ]
    filtered_q.sort(key=lambda kv: (kv[0], kv[1]))
    new_query = urllib.parse.urlencode(filtered_q)

    # Preserve SPA hash routes (#!/... or #/...), strip anchor fragments
    fragment = parsed.fragment
    if not (fragment.startswith("!/") or fragment.startswith("/")):
        fragment = ""

    return urllib.parse.urlunsplit((scheme, netloc, norm_path, new_query, fragment))
