# Output Format

Results must be displayed using the `display_results` tool with this structure:

## Summary Section

A 1-2 sentence summary of the user's situation and what was found.

## Categories

List the matched category names (human-readable, not keys).

## Services List

Each service entry must include:

| Field | Required | Description |
|-------|----------|-------------|
| name | Yes | Official name of the organization or program |
| description | Yes | What they offer, in 1-2 plain sentences |
| url | Yes | Direct URL to the service's website |
| contact | No | Phone number, email, or "See website" |
| category | Yes | Which category this service belongs to |

## Rules

- Maximum 10 services in a single response.
- Order services by relevance (most relevant first).
- Do not include services that are only tangentially related.
- If a URL was not found in search results, do not fabricate one.
