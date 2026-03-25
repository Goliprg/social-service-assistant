"""Page cache — stores fetched web pages to speed up follow-up queries.

When a page is fetched, its content is cached. If any sub-agent (same session
or different session) needs the same page, it gets it instantly from cache
instead of making another web request. Persists to disk across server restarts.
"""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger("agent")

CACHE_FILE = Path("page_cache.json")
CACHE_TTL_HOURS = 24

_cache: dict[str, dict] = {}


def _load_from_disk():
    global _cache
    if CACHE_FILE.exists():
        try:
            _cache = json.loads(CACHE_FILE.read_text())
            logger.info(f"[Cache] Loaded {len(_cache)} cached pages from disk")
        except Exception as e:
            logger.error(f"[Cache] Failed to load: {e}")
            _cache = {}


def _save_to_disk():
    try:
        CACHE_FILE.write_text(json.dumps(_cache, indent=2))
    except Exception as e:
        logger.error(f"[Cache] Failed to save: {e}")


def _is_expired(timestamp_str: str) -> bool:
    try:
        cached_time = datetime.fromisoformat(timestamp_str)
        return datetime.now() - cached_time > timedelta(hours=CACHE_TTL_HOURS)
    except Exception:
        return True


def get_cached_page(url: str) -> str | None:
    entry = _cache.get(url)
    if not entry:
        return None
    if _is_expired(entry.get("timestamp", "")):
        del _cache[url]
        _save_to_disk()
        return None
    logger.info(f"[Cache] HIT: {url}")
    return entry["content"]


def cache_page(url: str, content: str):
    if not content or "Fetch failed" in content or "HTTP 4" in content:
        return
    _cache[url] = {
        "content": content,
        "timestamp": datetime.now().isoformat(),
    }
    logger.info(f"[Cache] STORED: {url} ({len(content)} chars)")
    _save_to_disk()


def get_cached_urls() -> list[str]:
    """Return list of all non-expired cached URLs."""
    valid = []
    expired = []
    for url, entry in _cache.items():
        if _is_expired(entry.get("timestamp", "")):
            expired.append(url)
        else:
            valid.append(url)
    for url in expired:
        del _cache[url]
    if expired:
        _save_to_disk()
    return valid


# Load on import
_load_from_disk()
