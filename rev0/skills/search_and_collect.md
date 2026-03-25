# Search and Collect Skill

Search the web for social services relevant to the user's categorized needs, then organize the results.

## Steps

1. For each matched category, construct 1-2 targeted search queries.
   - Include the user's location in queries if available.
   - Use specific terms like "food bank in Denver" rather than generic "food help".
2. Call the `web_search` tool for each query (2-4 searches total).
3. Review all search results and identify actual services (skip news articles, blog posts, or irrelevant pages).
4. Deduplicate — if the same organization appears in multiple searches, keep it once.
5. Call the `display_results` tool with the organized list.

## Query Construction Examples

| Category | Location | Example Query |
|----------|----------|---------------|
| housing | Austin, TX | "rental assistance program Austin TX" |
| food | null | "food bank assistance program United States" |
| healthcare | New York | "free health clinic New York" |
| crisis | null | "domestic violence hotline national" |
