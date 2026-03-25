"""Self-contained tool implementations for web_search and web_fetch."""

import re
import logging
import httpx
from duckduckgo_search import DDGS
from cache import get_cached_page, cache_page

logger = logging.getLogger("agent")

# ── Per-agent URL allow-lists ────────────────────────────────────────────────
# Each sub-agent gets its own set so they don't interfere with each other.

_known_urls_by_agent: dict[str, set[str]] = {}


def get_known_urls(agent_id: str = "default") -> set[str]:
    if agent_id not in _known_urls_by_agent:
        _known_urls_by_agent[agent_id] = set()
    return _known_urls_by_agent[agent_id]


def clear_known_urls(agent_id: str = "default"):
    _known_urls_by_agent.pop(agent_id, None)


# ── Tool definitions (Anthropic API format) ──────────────────────────────────

TOOL_DEFINITIONS = [
    {
        "name": "web_search",
        "description": (
            "Search the web using DuckDuckGo. Returns results with title, URL, "
            "and snippet. ALWAYS search before fetching."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query string.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "web_fetch",
        "description": (
            "Fetch the text content of a web page. You can ONLY fetch URLs "
            "returned by a previous web_search call. Any other URL will be "
            "rejected. If you need a specific page, search for it first."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL to fetch (must come from web_search).",
                },
            },
            "required": ["url"],
        },
    },
]


# ── Tool execution ───────────────────────────────────────────────────────────

def execute_web_search(query: str, agent_id: str = "default") -> str:
    """Run a DuckDuckGo search and return formatted results."""
    logger.info(f"[{agent_id}:web_search] query={query}")
    known = get_known_urls(agent_id)
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=8))

        if not results:
            return "No results found."

        lines = []
        for i, r in enumerate(results, 1):
            url = r.get("href", r.get("link", "N/A"))
            known.add(url)
            lines.append(f"{i}. {r.get('title', 'No title')}")
            lines.append(f"   URL: {url}")
            lines.append(f"   {r.get('body', r.get('snippet', ''))}")
            lines.append("")

        return "\n".join(lines)

    except Exception as e:
        logger.error(f"[{agent_id}:web_search] error: {e}")
        return f"Search failed: {e}"


def execute_web_fetch(url: str, agent_id: str = "default") -> str:
    """Fetch a web page and return its text content."""
    logger.info(f"[{agent_id}:web_fetch] url={url}")
    known = get_known_urls(agent_id)

    # Check cache first — cached pages don't need to be in the allow-list
    cached = get_cached_page(url)
    if cached:
        return cached

    if url not in known:
        logger.warning(f"[{agent_id}:web_fetch] REJECTED — not from search: {url}")
        return (
            "REJECTED: You can only fetch URLs returned by web_search. "
            "Use web_search first to find the correct page."
        )

    try:
        with httpx.Client(follow_redirects=True, timeout=15) as client:
            resp = client.get(url, headers={
                "User-Agent": "Mozilla/5.0 (compatible; SocialServiceBot/1.0)"
            })
            resp.raise_for_status()

        text = resp.text
        text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", text)
        text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        text = text.replace("&nbsp;", " ").replace("&quot;", '"')
        text = re.sub(r"\s+", " ", text).strip()

        max_chars = 6000
        if len(text) > max_chars:
            text = text[:max_chars] + "\n\n[...truncated]"

        result = text if text else "Page returned no readable content."
        cache_page(url, result)
        return result

    except httpx.HTTPStatusError as e:
        logger.error(f"[{agent_id}:web_fetch] HTTP {e.response.status_code} for {url}")
        return (
            f"HTTP {e.response.status_code} — page not found. "
            "Move on and use search snippets instead."
        )
    except Exception as e:
        logger.error(f"[{agent_id}:web_fetch] error: {e}")
        return f"Fetch failed: {e}. Use search snippets instead."


def execute_tool(name: str, input_data: dict, agent_id: str = "default") -> str:
    """Dispatch a tool call by name."""
    if name == "web_search":
        return execute_web_search(input_data["query"], agent_id)
    elif name == "web_fetch":
        return execute_web_fetch(input_data["url"], agent_id)
    else:
        return f"Unknown tool: {name}"
