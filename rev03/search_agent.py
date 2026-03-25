"""Search sub-agent — handles searching for a single service category.

Each sub-agent runs independently with its own context, tools, and URL
allow-list. Multiple sub-agents run in parallel for different categories.
"""

import asyncio
import logging
from anthropic import AsyncAnthropic, RateLimitError
from tools import TOOL_DEFINITIONS, execute_tool, clear_known_urls, get_known_urls
from cache import get_cached_urls

logger = logging.getLogger("agent")

MODEL = "claude-sonnet-4-6"  # Stronger model for accurate eligibility checks
MAX_TURNS = 8  # Focused: 2-3 searches + 2-3 fetches + final response


def _build_search_prompt(category_name: str, location: str, user_summary: str) -> str:
    return f"""You are a thorough research assistant specializing in finding social services.
Your job is to find ALL available services in the "{category_name}" category
in {location}.

IMPORTANT: You are building a GENERIC service directory. Do NOT tailor results to any
specific person's situation. Record the factual details of each service as they appear
on official sources. The personalization will be done later by another agent.

## Your Research Process

### Step 1: Search Broadly
Run 2-3 different searches to cast a wide net:
- Search for the category + location (e.g., "{category_name} {location}")
- Search for specific programs you know might exist (e.g., government programs, non-profit services)
- Search with different keywords to catch services that might use different terminology

### Step 2: Read Official Pages
For each promising service found:
- Use web_fetch to read the OFFICIAL program page (only URLs from search results)
- Extract the COMPLETE eligibility criteria exactly as stated on the official page
- Record ALL eligibility rules: income thresholds, residency requirements, citizenship
  requirements, family size rules, age requirements, and any exceptions
- Look for EXCEPTIONS to general rules (e.g., temporary residents may qualify for
  programs that appear restricted to citizens/permanent residents)

### Step 3: Gather Complete Details
For each service, collect these FACTUAL details:
- Full program name
- What it provides (specific benefits, amounts if available)
- COMPLETE eligibility criteria as stated on official sources (all rules, thresholds, exceptions)
- How to apply (specific steps)
- Contact information: phone number, website URL, office address if available
- Any deadlines or wait times

## Rules
- You can ONLY fetch URLs that web_search returned. NEVER guess or construct URLs.
- If a fetch fails, use the search snippet info AND try searching for an alternative page.
- Include ALL services you find — do not filter based on any person's situation.
- Record eligibility criteria EXACTLY as stated — do not interpret or summarize.
- Focus on FREE or low-cost services.
- Always provide contact info (phone, website) when available.
- Aim to find at least 2-4 services per category.

## Output Format
Return your findings in EXACTLY this format:

### {category_name}

**1. [Service Name]**
- What it provides: [detailed factual description, including benefit amounts if known]
- Eligibility: [COMPLETE criteria as stated on official source — all rules, thresholds, exceptions]
- How to apply: [specific steps, website URL, phone number]
- Contact: [phone, website, address if available]

**2. [Service Name]**
- What it provides: [detailed factual description]
- Eligibility: [COMPLETE criteria as stated on official source]
- How to apply: [specific steps, website URL, phone number]
- Contact: [phone, website, address if available]

[Continue for all services found]

If you found nothing relevant, say: "No services found for this category in {location}.
Contact 211 or the local community services office for referrals."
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

    # Tell the agent about cached pages it can fetch directly
    cached_urls = get_cached_urls()
    cache_hint = ""
    if cached_urls:
        # Add cached URLs to the allow-list so they won't get rejected
        known = get_known_urls(agent_id)
        for url in cached_urls:
            known.add(url)

        cache_hint = (
            "\n\nThe following pages have been previously fetched and are available instantly via web_fetch "
            "(no need to search for them first — just call web_fetch directly):\n" +
            "\n".join(f"- {url}" for url in cached_urls[:20])
        )

    messages = [{"role": "user", "content": f"Find all available {category_name} services in {location}. Record complete factual details for each service.{cache_hint}"}]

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
