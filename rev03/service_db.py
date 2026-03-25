"""Structured service database — stores discovered services with parsed fields.

After a sub-agent finishes searching a category, its output (which is already
structured as markdown) is stored here keyed by location + category. On follow-up
queries, the orchestrator checks this database first and skips sub-agents for
categories that already have results.
"""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger("agent")

DB_FILE = Path("service_db.json")
DB_TTL_HOURS = 24

# Structure: {normalized_location -> {category_key -> {content: str, timestamp: str}}}
_db: dict[str, dict[str, dict]] = {}


def _load():
    global _db
    if DB_FILE.exists():
        try:
            _db = json.loads(DB_FILE.read_text())
            total = sum(len(cats) for cats in _db.values())
            logger.info(f"[ServiceDB] Loaded {total} cached category results")
        except Exception as e:
            logger.error(f"[ServiceDB] Failed to load: {e}")
            _db = {}


def _save():
    try:
        DB_FILE.write_text(json.dumps(_db, indent=2))
    except Exception as e:
        logger.error(f"[ServiceDB] Failed to save: {e}")


def _normalize(location: str) -> str:
    """Normalize location so variations like 'NL' and 'Newfoundland and Labrador' match."""
    loc = location.strip().lower()
    # Normalize common province/state abbreviations
    replacements = {
        "newfoundland and labrador": "nl",
        "newfoundland & labrador": "nl",
        "newfoundland": "nl",
        "british columbia": "bc",
        "new brunswick": "nb",
        "nova scotia": "ns",
        "prince edward island": "pei",
        "northwest territories": "nwt",
        "ontario": "on",
        "quebec": "qc",
        "alberta": "ab",
        "saskatchewan": "sk",
        "manitoba": "mb",
    }
    for full, abbrev in replacements.items():
        loc = loc.replace(full, abbrev)
    # Remove extra spaces
    loc = " ".join(loc.split())
    return loc


def _is_expired(timestamp_str: str) -> bool:
    try:
        cached_time = datetime.fromisoformat(timestamp_str)
        return datetime.now() - cached_time > timedelta(hours=DB_TTL_HOURS)
    except Exception:
        return True


def store_category_result(location: str, category_key: str, content: str):
    """Store a sub-agent's structured output for a category."""
    if not content or "Search failed" in content or "Search could not complete" in content:
        return

    loc = _normalize(location)
    if loc not in _db:
        _db[loc] = {}

    _db[loc][category_key] = {
        "content": content,
        "timestamp": datetime.now().isoformat(),
    }
    logger.info(f"[ServiceDB] STORED: {category_key} in {location} ({len(content)} chars)")
    _save()


def get_category_result(location: str, category_key: str) -> str | None:
    """Get cached sub-agent output for a category, or None if not available."""
    loc = _normalize(location)
    if loc not in _db:
        return None

    entry = _db[loc].get(category_key)
    if not entry:
        return None

    if _is_expired(entry.get("timestamp", "")):
        del _db[loc][category_key]
        _save()
        logger.info(f"[ServiceDB] EXPIRED: {category_key} in {location}")
        return None

    logger.info(f"[ServiceDB] HIT: {category_key} in {location}")
    return entry["content"]


def get_all_cached_categories(location: str) -> dict[str, str]:
    """Get all non-expired category results for a location.

    Returns {category_key: content} for each cached category.
    """
    loc = _normalize(location)
    if loc not in _db:
        return {}

    results = {}
    expired = []
    for cat_key, entry in _db[loc].items():
        if _is_expired(entry.get("timestamp", "")):
            expired.append(cat_key)
        else:
            results[cat_key] = entry["content"]

    for key in expired:
        del _db[loc][key]
    if expired:
        _save()

    return results


_load()
