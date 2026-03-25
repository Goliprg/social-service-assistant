"""Orchestrator agent — manages conversation and dispatches search sub-agents.

Flow:
1. Talks to user, gathers their situation (1-2 turns)
2. Identifies applicable service categories
3. Dispatches parallel sub-agents (one per category)
4. Assembles results into a comprehensive report
5. Supports follow-up questions
"""

import uuid
import json
import asyncio
import logging
from anthropic import AsyncAnthropic
from categories import CATEGORIES
from search_agent import run_search_agent
from service_db import store_category_result, get_category_result

# ── Logging ──────────────────────────────────────────────────────────────────

logger = logging.getLogger("agent")
logger.setLevel(logging.DEBUG)

file_handler = logging.FileHandler("agent.log")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter(
    "%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
))

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

logger.addHandler(file_handler)
logger.addHandler(console_handler)

# ── Config ───────────────────────────────────────────────────────────────────

MODEL = "claude-sonnet-4-6"

CATEGORY_LIST = "\n".join(
    f"- **{key}**: {cat['name']} — {cat['description']}"
    for key, cat in CATEGORIES.items()
)

ORCHESTRATOR_PROMPT = """You are a Social Service Assistant orchestrator. You help people
find government and community support services.

## Your Role
You manage the CONVERSATION with the user. You do NOT search for services yourself.
Instead, you identify what the user needs and use the `dispatch_searches` tool to
launch parallel searches across multiple categories.

## Workflow

### Step 1: Gather Information
Ask focused follow-up questions about:
- Location (city/state/province)
- Family size and children's ages
- Approximate income
- Immigration/residency status
- Any special circumstances (veteran, disability, etc.)
- What feels MOST URGENT

Ask at most 2-3 questions. Be empathetic and clear.

### Step 2: Dispatch Searches
Once you have enough information, call the `dispatch_searches` tool with:
- `location`: The user's location
- `user_summary`: A brief summary of their situation and needs
- `categories`: A list of category keys that apply

Available categories:
""" + CATEGORY_LIST + """

Think broadly — a person in need typically qualifies for 3-6 categories.

### Step 3: Present Results
After receiving search results, present them as a comprehensive report:

## Your Situation Summary
[Brief summary]

## Recommended Services
[The search results, organized by category]

## Next Steps
[Prioritized action items]

## Important Notes
[Warnings, deadlines, tips]

### Handling Follow-ups
If the user asks follow-up questions (e.g., "am I eligible for X?", "tell me more about Y"):
- If you can answer from the information already gathered, answer directly.
- If you need to search for more specific information, call `dispatch_searches` again
  with the relevant categories and an updated user_summary that includes the new details.

## Rules
1. ALWAYS identify 3+ categories when dispatching. Think broadly.
2. NEVER try to search yourself — always use dispatch_searches.
3. Be empathetic but efficient.
4. Include ALL results from sub-agents in your report — don't filter them out.
5. If a category returned no results, mention it and suggest the user check locally.
"""

# ── Tool definition for the orchestrator ─────────────────────────────────────

DISPATCH_TOOL = {
    "name": "dispatch_searches",
    "description": (
        "Launch parallel searches across multiple service categories. "
        "Each category is searched independently by a sub-agent. "
        "Returns combined results from all categories."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "The user's city/state/province.",
            },
            "user_summary": {
                "type": "string",
                "description": "Brief summary of the user's situation, needs, and any special circumstances.",
            },
            "categories": {
                "type": "array",
                "items": {"type": "string"},
                "description": f"List of category keys to search. Valid keys: {', '.join(CATEGORIES.keys())}",
            },
        },
        "required": ["location", "user_summary", "categories"],
    },
}

# ── Session store ────────────────────────────────────────────────────────────

_sessions: dict[str, list[dict]] = {}


# ── Dispatch sub-agents ──────────────────────────────────────────────────────

MAX_CONCURRENT_AGENTS = 2  # Stay under 30k tokens/min rate limit

async def _dispatch_searches(location: str, user_summary: str, categories: list[str]) -> str:
    """Run search sub-agents, skipping categories already in the service database."""
    valid_categories = [c for c in categories if c in CATEGORIES]
    if not valid_categories:
        return "No valid categories provided."

    # Check service database first — skip categories we already have
    cached_results = []
    categories_to_search = []

    for cat_key in valid_categories:
        cached = get_category_result(location, cat_key)
        if cached:
            cached_results.append((cat_key, cached))
        else:
            categories_to_search.append(cat_key)

    if cached_results:
        logger.info(f"[Dispatch] From database: {[c for c, _ in cached_results]}")
    if categories_to_search:
        logger.info(f"[Dispatch] Need to search: {categories_to_search}")
    else:
        logger.info(f"[Dispatch] All categories served from database!")

    # Launch sub-agents only for categories not in database
    search_results = []
    if categories_to_search:
        semaphore = asyncio.Semaphore(MAX_CONCURRENT_AGENTS)

        async def _run_with_limit(cat_key: str) -> tuple[str, str]:
            async with semaphore:
                cat_name = CATEGORIES[cat_key]["name"]
                logger.info(f"[Dispatch] Starting {cat_key}")
                result = await run_search_agent(
                    category_key=cat_key,
                    category_name=cat_name,
                    location=location,
                    user_summary=user_summary,
                )
                return cat_key, result

        tasks = [_run_with_limit(cat_key) for cat_key in categories_to_search]
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        for item in raw_results:
            if isinstance(item, Exception):
                logger.error(f"[Dispatch] Agent failed: {item}")
                search_results.append(("unknown", "### Service Category\n\nSearch failed. Please check locally or try again."))
            else:
                cat_key, result = item
                # Store in database for future use
                store_category_result(location, cat_key, result)
                search_results.append((cat_key, result))

    # Combine all results in the original category order
    all_results = {cat_key: content for cat_key, content in cached_results + search_results}
    combined = []
    for cat_key in valid_categories:
        if cat_key in all_results:
            combined.append(all_results[cat_key])

    logger.info(f"[Dispatch] Done — {len(cached_results)} from DB, {len(search_results)} from search")
    return "\n\n---\n\n".join(combined)


# ── Orchestrator turn ────────────────────────────────────────────────────────

async def run_agent_turn(session_id: str | None, user_message: str) -> dict:
    """Run a single conversation turn with the orchestrator.

    The orchestrator either:
    - Asks follow-up questions (returns text)
    - Dispatches sub-agents and assembles results (returns report)
    """
    # Session management
    if not session_id or session_id not in _sessions:
        session_id = str(uuid.uuid4())
        _sessions[session_id] = []
        logger.info(f"[Session] new session_id={session_id}")

    messages = _sessions[session_id]
    messages.append({"role": "user", "content": user_message})

    logger.info(f"[Turn Start] session={session_id} | messages={len(messages)} | user={user_message[:100]}...")

    client = AsyncAnthropic()
    result_text = ""

    # Orchestrator loop — usually 1-2 iterations (ask or dispatch+respond)
    max_iterations = 5
    for i in range(max_iterations):
        logger.debug(f"[Orchestrator] iteration={i+1} | messages={len(messages)}")

        response = await client.messages.create(
            model=MODEL,
            max_tokens=8096,
            system=ORCHESTRATOR_PROMPT,
            tools=[DISPATCH_TOOL],
            messages=messages,
        )

        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            result_text = "".join(
                block.text for block in response.content
                if block.type == "text"
            )
            logger.info(f"[Orchestrator] Done — text response, length={len(result_text)}")
            break

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use" and block.name == "dispatch_searches":
                    logger.info(f"[Orchestrator] Dispatching: {block.input}")
                    search_results = await _dispatch_searches(
                        location=block.input.get("location", ""),
                        user_summary=block.input.get("user_summary", ""),
                        categories=block.input.get("categories", []),
                    )
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": search_results,
                    })

            messages.append({"role": "user", "content": tool_results})
            # After getting results, the orchestrator will format them — loop continues

    if not result_text:
        result_text = "I'm sorry, something went wrong while processing your request. Please try again."

    # Clean session: keep only user messages and assistant text responses
    _sessions[session_id] = _clean_for_storage(messages)

    logger.info(f"[Turn End] session={session_id} | stored={len(_sessions[session_id])} | length={len(result_text)}")

    return {
        "session_id": session_id,
        "response": result_text,
        "is_final": False,
    }


def _clean_for_storage(messages: list[dict]) -> list[dict]:
    """Keep only user text messages and assistant text responses."""
    cleaned = []
    for msg in messages:
        if msg["role"] == "user" and isinstance(msg["content"], str):
            cleaned.append(msg)
        elif msg["role"] == "assistant":
            content = msg["content"]
            if isinstance(content, str) and content.strip():
                cleaned.append(msg)
            elif isinstance(content, list):
                texts = []
                for block in content:
                    if hasattr(block, "text") and block.text:
                        texts.append(block.text)
                    elif isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                        texts.append(block["text"])
                if texts:
                    cleaned.append({"role": "assistant", "content": "\n".join(texts)})
    return cleaned


# ── CLI testing ──────────────────────────────────────────────────────────────

async def main():
    print("=== Social Service Assistant (v3 — Sub-agents) ===")
    print("Describe your situation and I'll help you find support services.")
    print("Type 'quit' to exit.\n")

    session_id = None

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "quit":
            break

        result = await run_agent_turn(session_id, user_input)
        session_id = result["session_id"]
        print(f"\nAssistant: {result['response']}\n")


if __name__ == "__main__":
    import anyio
    anyio.run(main)
