"""Orchestrator agent — manages conversation and dispatches search sub-agents.

Rev04: Sub-agents batch tool calls (parallel searches + parallel fetches)
to reduce API round-trips from ~6 per category to ~3.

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
For follow-up questions (e.g., "am I eligible for X?", "tell me more about Y",
"what's the phone number for Z?"):
- Use `lookup_services` to find the relevant services from what was already searched.
  This is INSTANT — no web searches needed. Pass keywords from the user's question.
- Only use `dispatch_searches` if the user asks about a category that hasn't been searched yet.

## Rules
1. ALWAYS identify 3+ categories when dispatching. Think broadly.
2. NEVER try to search yourself — always use dispatch_searches for initial searches.
3. For follow-ups, ALWAYS use lookup_services first — it's instant and costs nothing.
4. Be empathetic but efficient.
5. Include ALL results from sub-agents in your report — don't filter them out.
6. If a category returned no results, mention it and suggest the user check locally.
"""

# ── Tool definitions for the orchestrator ─────────────────────────────────────

DISPATCH_TOOL = {
    "name": "dispatch_searches",
    "description": (
        "Launch parallel searches across multiple service categories. "
        "Each category is searched independently by a sub-agent. "
        "Returns combined results from all categories. "
        "Use this for the INITIAL search. For follow-up questions, use lookup_services instead."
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

LOOKUP_TOOL = {
    "name": "lookup_services",
    "description": (
        "Search the services already found in this conversation. "
        "Returns matching services as structured data — much faster than dispatch_searches. "
        "Use this for follow-up questions like 'am I eligible for X?', 'tell me more about Y', "
        "'what's the phone number for Z?'. Only use dispatch_searches if you need to search "
        "NEW categories that haven't been searched yet."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Keywords to search for in service names, descriptions, and eligibility criteria.",
            },
            "category": {
                "type": "string",
                "description": "Optional: filter by category key to narrow results.",
            },
        },
        "required": ["query"],
    },
}

# ── Session store ────────────────────────────────────────────────────────────

_sessions: dict[str, list[dict]] = {}

# Per-session structured service cache: {session_id -> [service_dict, ...]}
# Stores all discovered services as structured JSON objects.
# On follow-ups, we search this locally instead of re-running sub-agents.
_session_services: dict[str, list[dict]] = {}
# Track which categories have been searched: {session_id -> set(category_key)}
_session_searched: dict[str, set[str]] = {}


# ── Dispatch sub-agents ──────────────────────────────────────────────────────

MAX_CONCURRENT_AGENTS = 2  # Stay under 30k tokens/min rate limit


def _parse_services_json(raw_text: str, category_key: str) -> list[dict]:
    """Parse the sub-agent's JSON output into a list of service dicts."""
    # Try to extract JSON array from the response (might have extra text around it)
    text = raw_text.strip()

    # Find the JSON array in the text
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            services = json.loads(text[start:end + 1])
            if isinstance(services, list):
                # Tag each service with its category key
                for svc in services:
                    svc["category_key"] = category_key
                return services
        except json.JSONDecodeError:
            pass

    logger.warning(f"[Parse] Could not parse JSON from {category_key}, storing as raw text")
    # Fallback: store the raw text as a single "service" so it's not lost
    return [{
        "name": CATEGORIES.get(category_key, {}).get("name", category_key),
        "category": CATEGORIES.get(category_key, {}).get("name", category_key),
        "category_key": category_key,
        "provides": raw_text,
        "eligibility": "",
        "how_to_apply": "",
        "contact": "",
        "notes": "Raw results — could not parse structured data",
    }]


def _lookup_services(session_id: str, query: str, category: str | None = None) -> str:
    """Search the session's cached services by keyword. Returns matching services as JSON."""
    services = _session_services.get(session_id, [])
    if not services:
        return "No services have been searched yet. Use dispatch_searches first."

    # Filter by category if specified
    if category:
        services = [s for s in services if s.get("category_key") == category]

    # Keyword search across all text fields
    keywords = query.lower().split()
    matches = []
    for svc in services:
        searchable = " ".join(str(v) for v in svc.values()).lower()
        if all(kw in searchable for kw in keywords):
            matches.append(svc)

    if not matches:
        # Fallback: match ANY keyword instead of ALL
        for svc in services:
            searchable = " ".join(str(v) for v in svc.values()).lower()
            if any(kw in searchable for kw in keywords):
                matches.append(svc)

    if not matches:
        return f"No services found matching '{query}'. Try different keywords or use dispatch_searches for new categories."

    logger.info(f"[Lookup] query='{query}' matched {len(matches)} services")
    return json.dumps(matches, indent=2)


async def _dispatch_searches(session_id: str, location: str, user_summary: str, categories: list[str]) -> str:
    """Run search sub-agents, skipping categories already searched in this session."""
    valid_categories = [c for c in categories if c in CATEGORIES]
    if not valid_categories:
        return "No valid categories provided."

    searched = _session_searched.setdefault(session_id, set())

    # Split into already-searched vs. needs-search
    already_done = [c for c in valid_categories if c in searched]
    categories_to_search = [c for c in valid_categories if c not in searched]

    if already_done:
        logger.info(f"[Dispatch] Already searched (skipping): {already_done}")
    if categories_to_search:
        logger.info(f"[Dispatch] Need to search: {categories_to_search}")
    else:
        logger.info(f"[Dispatch] All categories already searched!")

    # Launch sub-agents only for new categories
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

        all_services = _session_services.setdefault(session_id, [])
        for item in raw_results:
            if isinstance(item, Exception):
                logger.error(f"[Dispatch] Agent failed: {item}")
            else:
                cat_key, raw_text = item
                services = _parse_services_json(raw_text, cat_key)
                all_services.extend(services)
                searched.add(cat_key)
                logger.info(f"[Dispatch] Parsed {len(services)} services from {cat_key}")

    # Build response: for each requested category, format the services we have
    all_services = _session_services.get(session_id, [])
    combined = []
    for cat_key in valid_categories:
        cat_services = [s for s in all_services if s.get("category_key") == cat_key]
        cat_name = CATEGORIES[cat_key]["name"]
        if cat_services:
            section = f"### {cat_name}\n\n"
            for i, svc in enumerate(cat_services, 1):
                section += f"**{i}. {svc.get('name', 'Unknown Service')}**\n"
                section += f"- What it provides: {svc.get('provides', 'N/A')}\n"
                section += f"- Eligibility: {svc.get('eligibility', 'N/A')}\n"
                section += f"- How to apply: {svc.get('how_to_apply', 'N/A')}\n"
                section += f"- Contact: {svc.get('contact', 'N/A')}\n"
                if svc.get("notes"):
                    section += f"- Notes: {svc['notes']}\n"
                section += "\n"
            combined.append(section.strip())
        else:
            combined.append(f"### {cat_name}\n\nNo services found. Please check locally or try again.")

    logger.info(f"[Dispatch] Done — {len(all_services)} total services in session")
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
            max_tokens=8192,
            system=ORCHESTRATOR_PROMPT,
            tools=[DISPATCH_TOOL, LOOKUP_TOOL],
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
                if block.type != "tool_use":
                    continue

                if block.name == "dispatch_searches":
                    logger.info(f"[Orchestrator] Dispatching: {block.input}")
                    result = await _dispatch_searches(
                        session_id=session_id,
                        location=block.input.get("location", ""),
                        user_summary=block.input.get("user_summary", ""),
                        categories=block.input.get("categories", []),
                    )
                elif block.name == "lookup_services":
                    logger.info(f"[Orchestrator] Lookup: {block.input}")
                    result = _lookup_services(
                        session_id=session_id,
                        query=block.input.get("query", ""),
                        category=block.input.get("category"),
                    )
                else:
                    result = f"Unknown tool: {block.name}"

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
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
    print("=== Social Service Assistant (v4 — Batched tool calls) ===")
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
