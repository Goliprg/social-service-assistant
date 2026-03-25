"""Social Service Assistant Agent using Claude Agent SDK."""

import anyio
import logging
from datetime import datetime
from claude_agent_sdk import (
    ClaudeSDKClient,
    ClaudeAgentOptions,
    AssistantMessage,
    ResultMessage,
    SystemMessage,
    TextBlock,
)
from categories import CATEGORIES

# Set up logging to both file and console
logger = logging.getLogger("agent")
logger.setLevel(logging.DEBUG)

# File handler — detailed logs
file_handler = logging.FileHandler("agent.log")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter(
    "%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
))

# Console handler — key events only
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

logger.addHandler(file_handler)
logger.addHandler(console_handler)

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
Run separate WebSearch queries for EACH identified category. For example, if you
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
- Use WebFetch to read the OFFICIAL program page — do NOT rely on search snippets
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
"""


async def run_agent_turn(session_id: str | None, user_message: str) -> dict:
    """Run a single turn of the agent conversation.

    Args:
        session_id: Existing session ID for multi-turn, or None for new conversation.
        user_message: The user's message.

    Returns:
        dict with keys: session_id, response, is_final
    """
    options = ClaudeAgentOptions(
        allowed_tools=["WebSearch", "WebFetch"],
        system_prompt=SYSTEM_PROMPT,
        permission_mode="bypassPermissions",
        model="claude-sonnet-4-6",
        max_turns=15,
    )

    if session_id:
        options = ClaudeAgentOptions(
            resume=session_id,
            permission_mode="bypassPermissions",
        )

    result_text = ""
    new_session_id = session_id
    stop_reason = None

    logger.info(f"[Turn Start] session={session_id or 'NEW'} | user_message={user_message[:100]}...")

    try:
        async with ClaudeSDKClient(options=options) as client:
            await client.query(user_message)
            async for message in client.receive_response():
                # Log every message type we receive from the SDK
                msg_type = type(message).__name__
                logger.debug(f"[SDK Message] type={msg_type} | {message}")

                if isinstance(message, SystemMessage):
                    logger.info(f"[System] subtype={message.subtype} | data={message.data}")
                    if message.subtype == "init":
                        new_session_id = message.data.get("session_id")
                        logger.info(f"[Session] id={new_session_id}")
                elif isinstance(message, AssistantMessage):
                    for block in message.content:
                        if isinstance(block, TextBlock):
                            result_text += block.text
                            logger.info(f"[Assistant] {block.text[:200]}...")
                        else:
                            logger.debug(f"[Assistant Block] type={type(block).__name__}")
                elif isinstance(message, ResultMessage):
                    result_text = message.result
                    stop_reason = message.stop_reason
                    logger.info(f"[Result] stop_reason={stop_reason} | length={len(result_text)}")
                else:
                    logger.debug(f"[Unknown Message] type={msg_type}")

    except Exception as e:
        logger.error(f"[Error] {type(e).__name__}: {e}", exc_info=True)
        raise

    # Determine if the conversation is complete (agent gave final report)
    is_final = "## Recommended Services" in result_text

    logger.info(f"[Turn End] session={new_session_id} | is_final={is_final} | response_length={len(result_text)}")

    return {
        "session_id": new_session_id,
        "response": result_text,
        "is_final": is_final,
    }


# For testing from the command line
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
    anyio.run(main)
