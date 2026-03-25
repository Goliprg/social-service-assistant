# Categorize Skill

Analyze the user's described situation and classify it into predefined categories.

## Steps

1. Read the user's input carefully.
2. Identify which social service categories are relevant (1-3 max).
3. Extract the user's location if mentioned.
4. Call the `categorize` tool with the matched categories, a summary, and location.

## Guidelines

- Choose the most specific categories that apply.
- If the user's problem spans multiple areas (e.g., lost job AND can't pay rent), select all relevant categories.
- Summarize the core need in plain language, not category jargon.
- If no location is stated, set location to null — do not guess.
