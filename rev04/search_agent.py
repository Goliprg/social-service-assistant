"""Search sub-agent — handles searching for a single service category.

Each sub-agent runs independently with its own context, tools, and URL
allow-list. Multiple sub-agents run in parallel for different categories.
"""

import asyncio
import logging
from anthropic import AsyncAnthropic, RateLimitError
from tools import TOOL_DEFINITIONS, execute_tool, clear_known_urls

logger = logging.getLogger("agent")

MODEL = "claude-sonnet-4-6"  # Stronger model for accurate eligibility checks
MAX_TURNS = 5  # 1 search + 1 fetch + 1 summary + 2 buffer for retries


def _build_search_prompt(category_name: str, location: str, user_summary: str) -> str:
    return f"""You are a research assistant finding social services in the "{category_name}" category in {location}.

You MUST follow this EXACT 3-step process. Do NOT deviate.

## Step 1: Search (YOUR FIRST RESPONSE)
In your VERY FIRST response, call 2-3 web_search tools simultaneously.
Do NOT do anything else in this step. Just search.

## Step 2: Fetch (YOUR SECOND RESPONSE)
Look at the search results from Step 1. Pick the 3-5 most relevant URLs
that appeared in the search results. Call web_fetch for ALL of them simultaneously.

CRITICAL: You can ONLY fetch URLs that appeared in web_search results.
Copy-paste the EXACT URLs from the search results. Do NOT modify, shorten,
or construct URLs. If a search returned "https://example.com/programs/housing-assistance",
fetch exactly that URL, not "https://example.com/programs/" or "https://example.com/".

If no search results had useful URLs, skip to Step 3 using the search snippets.

## Step 3: Output JSON (YOUR THIRD RESPONSE)
Based on search snippets AND fetched page content, return a JSON array of services.
Use information from BOTH search snippets and fetched pages. Do NOT discard search
snippet information just because a fetch failed.

RULES:
- Do NOT search more than once. You get ONE round of searches (Step 1), then you MUST fetch.
- Do NOT do additional searches after Step 1. Move on to fetching.
- Do NOT skip fetching. After searching, you MUST fetch pages.
- If a fetch is rejected, use the search snippet information instead.
- Focus on FREE or low-cost services.
- Aim to find at least 2-4 services.

## Output Format (Step 3)
Return ONLY a JSON array, no other text:

[
  {{
    "name": "Full Program Name",
    "category": "{category_name}",
    "provides": "What the service provides, including benefit amounts if known",
    "eligibility": "Complete eligibility criteria as stated on official source",
    "how_to_apply": "Specific steps, website URL, phone number",
    "contact": "Phone, website, address if available",
    "notes": "Deadlines, wait times, or other important details (optional)"
  }}
]

If you truly found nothing, return: []
"""


async def run_search_agent(
    category_key: str,
    category_name: str,
    location: str,
    user_summary: str,
) -> str:
    """Run a sub-agent to search for services in one category.

    Returns the sub-agent's text output (structured service listings).
    """
    agent_id = f"search-{category_key}"
    logger.info(f"[{agent_id}] Starting — {category_name} in {location}")

    system_prompt = _build_search_prompt(category_name, location, user_summary)
    client = AsyncAnthropic()

    messages = [{"role": "user", "content": f"Find all available {category_name} services in {location}. Record complete factual details for each service."}]

    turns = 0
    result_text = ""

    try:
        while turns < MAX_TURNS:
            turns += 1
            logger.debug(f"[{agent_id}] turn={turns} | messages={len(messages)}")

            # Retry with backoff on rate limit errors
            for attempt in range(4):
                try:
                    response = await client.messages.create(
                        model=MODEL,
                        max_tokens=6000,
                        system=system_prompt,
                        tools=TOOL_DEFINITIONS,
                        messages=messages,
                    )
                    break
                except RateLimitError:
                    wait = (attempt + 1) * 15  # 15s, 30s, 45s, 60s
                    logger.warning(f"[{agent_id}] Rate limited, waiting {wait}s (attempt {attempt+1}/4)")
                    await asyncio.sleep(wait)
            else:
                logger.error(f"[{agent_id}] Rate limit exhausted after 4 retries")
                result_text = f"### {category_name}\n\nSearch could not complete due to rate limits. Please try again in a minute."
                break

            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                result_text = "".join(
                    block.text for block in response.content
                    if block.type == "text"
                )
                logger.info(f"[{agent_id}] Done in {turns} turns | length={len(result_text)}")
                break

            if response.stop_reason == "tool_use":
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        logger.info(f"[{agent_id}] {block.name}({block.input})")
                        output = execute_tool(block.name, block.input, agent_id)
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": output,
                        })
                messages.append({"role": "user", "content": tool_results})
            else:
                result_text = "".join(
                    block.text for block in response.content
                    if block.type == "text"
                )
                break

        if not result_text:
            # Hit max turns — ask for final answer without tools
            messages.append({"role": "user", "content": "Wrap up now. Return your findings with whatever you have."})
            response = await client.messages.create(
                model=MODEL,
                max_tokens=6000,
                system=system_prompt,
                messages=messages,
            )
            result_text = "".join(
                block.text for block in response.content
                if block.type == "text"
            )

    except Exception as e:
        logger.error(f"[{agent_id}] Error: {e}", exc_info=True)
        result_text = f"### {category_name}\n\nSearch failed due to an error. Please try again."
    finally:
        clear_known_urls(agent_id)

    return result_text
