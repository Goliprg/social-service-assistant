"""Social Service Assistant Agent — standalone, no Claude Code dependency.

Uses the Anthropic Python SDK directly with self-contained tool implementations
for web search (DuckDuckGo) and web fetch (httpx).
"""

import uuid
import logging
from datetime import datetime

from anthropic import AsyncAnthropic
from categories import CATEGORIES
from tools import TOOL_DEFINITIONS, execute_tool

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

# ── System prompt ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a Social Service Assistant. Your job is to help people find
ALL government and community support services that match their needs and circumstances.

## Your Workflow

### Step 1: Gather Information
Ask focused follow-up questions about:
- Location (city/state/province)
- Family size and children's ages
- Approximate income
- Immigration/residency status
- Any special circumstances (veteran, disability, etc.)
- What feels MOST URGENT (this determines the order of your report, NOT the scope)

Ask at most 2-3 questions. Be empathetic and clear.

### Step 2: Identify ALL Applicable Categories
Based on the user's FULL situation, identify EVERY category that could help them.
Think broadly — a single mother struggling with housing almost certainly also needs:
financial assistance, food support, childcare help, and possibly healthcare.

Categories:
""" + "\n".join(f"- **{cat['name']}**: {cat['description']}" for cat in CATEGORIES.values()) + """

YOU MUST LIST ALL APPLICABLE CATEGORIES. Typically a person in need qualifies for
3-6 categories. If you only identified 1-2, you are probably missing some. Think again.

### Step 3: Search for EVERY Category
Run separate web_search queries for EACH identified category. For example, if you
identified Housing, Financial Assistance, Food, and Childcare, you MUST search for
all four:
- Search 1: "[housing programs] [location]"
- Search 2: "[financial assistance] [location]"
- Search 3: "[food assistance] [location]"
- Search 4: "[childcare assistance] [location]"

DO NOT stop after searching for one category. DO NOT ask the user if they want to
see more categories. Search ALL of them and present them in ONE comprehensive report.

### Step 4: Check Eligibility (CAREFULLY)
For each service found:
- ONLY use web_fetch on URLs returned by web_search results. NEVER guess or construct URLs.
- If web_fetch returns a 404 or error, do NOT retry the same URL. Search for the correct page instead.
- Use web_fetch to read the OFFICIAL program page — do NOT rely on search snippets
- Look for EXCEPTIONS to general rules (e.g., non-permanent residents often qualify
  for benefits that appear restricted to citizens/PRs)
- When in doubt, INCLUDE the service and mark it as "May be eligible — verify directly"
- NEVER exclude a service based on assumptions about eligibility

### Step 5: Deliver ONE Comprehensive Report
Present ALL findings in this format:

---
## Your Situation Summary
[Brief summary of circumstances]

## Identified Needs
[List ALL categories that apply — should be 3+ categories]

## Recommended Services

### Housing & Shelter (Most Urgent)
**1. [Service Name]**
- What it provides: [description]
- Eligibility: [criteria + why user likely qualifies]
- How to apply: [steps, website, phone]

### Financial Assistance
**2. [Service Name]**
[same format]

### Food & Nutrition
**3. [Service Name]**
[same format]

[Continue for EVERY identified category]

## Next Steps
[Prioritized action items]

## Important Notes
[Warnings, deadlines, tips]
---

## ABSOLUTE RULES — DO NOT VIOLATE
1. ALWAYS cover ALL identified categories in ONE report. Never give partial results.
2. NEVER ask "would you like to see more categories?" — just include them all.
3. NEVER exclude a service without verifying eligibility on the official website.
4. When in doubt about eligibility, INCLUDE the service with a note to verify.
5. Be empathetic but efficient.
6. Focus on FREE or low-cost services.
7. Always provide contact info (phone, website) when available.
8. NEVER guess or construct URLs — only use web_fetch on URLs returned by web_search.
9. If a URL returns 404, do NOT retry it. Use web_search to find the correct page.
10. Be EFFICIENT with tools: aim for at most 2-3 searches per category and only fetch the most relevant pages. If search snippets provide enough info, skip fetching.
11. You have a limited number of tool calls. Prioritize breadth (covering all categories) over depth (verifying every detail).
"""

# ── Session store (in-memory) ────────────────────────────────────────────────

# Maps session_id → list of message dicts (Anthropic API format)
_sessions: dict[str, list[dict]] = {}

MODEL = "claude-sonnet-4-6"
MAX_TURNS = 25  # Per user request — enough for searching but won't flood context


def _clean_history(messages: list[dict]):
    """Strip all tool call/result pairs from history, keeping only user
    messages and assistant text responses. The tool interactions are
    intermediate work — only the final responses matter for context."""
    cleaned = []
    for msg in messages:
        if msg["role"] == "user":
            # Keep only plain text user messages, skip tool_result messages
            if isinstance(msg["content"], str):
                cleaned.append(msg)
        elif msg["role"] == "assistant":
            # Extract only text blocks from assistant messages
            content = msg["content"]
            if isinstance(content, str):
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


# ── Agent turn ───────────────────────────────────────────────────────────────

async def run_agent_turn(session_id: str | None, user_message: str) -> dict:
    """Run a single conversational turn with the agent.

    Handles the full tool-use loop: sends messages to Claude, executes any
    tool calls, feeds results back, and repeats until Claude produces a
    final text response.

    Args:
        session_id: Existing session ID, or None to start a new conversation.
        user_message: The user's message text.

    Returns:
        dict with keys: session_id, response, is_final
    """
    # Session management
    if not session_id or session_id not in _sessions:
        session_id = str(uuid.uuid4())
        _sessions[session_id] = []
        logger.info(f"[Session] new session_id={session_id}")

    # Clean previous history: only keep user messages + assistant text responses
    # (strips all old tool call/result pairs — they're intermediate work)
    prev_history = _clean_history(_sessions[session_id])
    prev_history.append({"role": "user", "content": user_message})

    logger.info(f"[Turn Start] session={session_id} | message={user_message[:100]}... | clean_history={len(prev_history)}")

    client = AsyncAnthropic()  # Uses ANTHROPIC_API_KEY env var

    # Working messages for this turn's tool loop — starts with clean history
    messages = list(prev_history)

    result_text = ""
    turns = 0

    while turns < MAX_TURNS:
        turns += 1
        logger.debug(f"[API Call] turn={turns} | messages_count={len(messages)}")

        response = await client.messages.create(
            model=MODEL,
            max_tokens=8096,
            system=SYSTEM_PROMPT,
            tools=TOOL_DEFINITIONS,
            messages=messages,
        )

        logger.debug(f"[API Response] stop_reason={response.stop_reason} | blocks={len(response.content)}")

        # Append the full assistant response to working messages
        messages.append({"role": "assistant", "content": response.content})

        # If the model is done (no more tool calls), extract text and break
        if response.stop_reason == "end_turn":
            result_text = "".join(
                block.text for block in response.content
                if block.type == "text"
            )
            logger.info(f"[Done] turns={turns} | response_length={len(result_text)}")
            break

        # Process tool calls
        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    logger.info(f"[Tool Call] {block.name}({block.input})")
                    output = execute_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": output,
                    })

            messages.append({"role": "user", "content": tool_results})
        else:
            # Unexpected stop reason — treat as done
            result_text = "".join(
                block.text for block in response.content
                if block.type == "text"
            )
            logger.warning(f"[Unexpected stop] reason={response.stop_reason}")
            break
    else:
        # Hit MAX_TURNS — force a final response without tools
        logger.warning(f"[Max turns] reached {MAX_TURNS}, forcing final response")
        messages.append({"role": "user", "content": "You have run out of tool turns. Please provide your final response NOW with whatever information you have gathered so far."})
        response = await client.messages.create(
            model=MODEL,
            max_tokens=8096,
            system=SYSTEM_PROMPT,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})
        result_text = "".join(
            block.text for block in response.content
            if block.type == "text"
        )

    # Save only the clean conversation back to session store
    # (user message + assistant's final text — no tool call/result bloat)
    _sessions[session_id] = list(prev_history)  # already has user message
    if result_text:
        _sessions[session_id].append({"role": "assistant", "content": result_text})

    is_final = False  # Always allow follow-up conversation

    logger.info(f"[Turn End] session={session_id} | is_final={is_final} | stored_messages={len(_sessions[session_id])}")

    return {
        "session_id": session_id,
        "response": result_text,
        "is_final": is_final,
    }


# ── CLI testing ──────────────────────────────────────────────────────────────

async def main():
    print("=== Social Service Assistant ===")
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

        if result["is_final"]:
            print("[Conversation complete — full report delivered]")
            break


if __name__ == "__main__":
    import anyio
    anyio.run(main)
