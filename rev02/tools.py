"""Self-contained tool implementations for web_search and web_fetch."""

import re
import logging
import httpx
from duckduckgo_search import DDGS

logger = logging.getLogger("agent")

# ── Track URLs that search actually returned ─────────────────────────────────

_known_urls: set[str] = set()


def reset_known_urls():
    """Clear the known URL set (call when starting a new session)."""
    _known_urls.clear()


# ── Tool definitions (Anthropic API format) ──────────────────────────────────

TOOL_DEFINITIONS = [
    {
        "name": "web_search",
        "description": (
            "Search the web using DuckDuckGo. Returns a list of results with "
            "title, URL, and snippet. Use this to find social services, government "
            "programs, and community resources. ALWAYS search first before fetching pages."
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
            "Fetch the text content of a web page. You can ONLY fetch URLs that "
            "were returned by a previous web_search call. Any other URL will be "
            "rejected. If you need a specific page, search for it first."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL to fetch (must have been returned by web_search).",
                },
            },
            "required": ["url"],
        },
    },
]


# ── Tool execution ───────────────────────────────────────────────────────────

def execute_web_search(query: str) -> str:
    """Run a DuckDuckGo search and return formatted results."""
    logger.info(f"[Tool:web_search] query={query}")
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=8))

        if not results:
            return "No results found."

        lines = []
        for i, r in enumerate(results, 1):
            url = r.get('href', r.get('link', 'N/A'))
            _known_urls.add(url)
            lines.append(f"{i}. {r.get('title', 'No title')}")
            lines.append(f"   URL: {url}")
            lines.append(f"   {r.get('body', r.get('snippet', ''))}")
            lines.append("")

        return "\n".join(lines)

    except Exception as e:
        logger.error(f"[Tool:web_search] error: {e}")
        return f"Search failed: {e}"


def execute_web_fetch(url: str) -> str:
    """Fetch a web page and return its text content (stripped of HTML)."""
    logger.info(f"[Tool:web_fetch] url={url}")

    # Only allow URLs that came from search results
    if url not in _known_urls:
        logger.warning(f"[Tool:web_fetch] REJECTED — URL not from search results: {url}")
        return (
            "REJECTED: You can only fetch URLs returned by web_search. "
            "This URL was not in any search result. Use web_search first to find the correct page."
        )

    try:
        with httpx.Client(follow_redirects=True, timeout=15) as client:
            resp = client.get(url, headers={
                "User-Agent": "Mozilla/5.0 (compatible; SocialServiceBot/1.0)"
            })
            resp.raise_for_status()

        text = resp.text
        # Remove script and style blocks
        text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
        # Remove HTML tags
        text = re.sub(r"<[^>]+>", " ", text)
        # Decode common entities
        text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        text = text.replace("&nbsp;", " ").replace("&quot;", '"')
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # Truncate to keep context manageable
        max_chars = 6000
        if len(text) > max_chars:
            text = text[:max_chars] + "\n\n[...truncated]"

        return text if text else "Page returned no readable content."

    except httpx.HTTPStatusError as e:
        logger.error(f"[Tool:web_fetch] HTTP {e.response.status_code} for {url}")
        return (
            f"HTTP {e.response.status_code} — page not found. "
            "Move on to the next service. Use search snippets if they have enough info."
        )
    except Exception as e:
        logger.error(f"[Tool:web_fetch] error: {e}")
        return f"Fetch failed: {e}. Move on and use search snippets instead."


def execute_tool(name: str, input_data: dict) -> str:
    """Dispatch a tool call by name."""
    if name == "web_search":
        return execute_web_search(input_data["query"])
    elif name == "web_fetch":
        return execute_web_fetch(input_data["url"])
    else:
        return f"Unknown tool: {name}"
