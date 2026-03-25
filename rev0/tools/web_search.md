# web_search

Search the web for social services matching a query string.

## Parameters

- **query** (string, required): Search query to find relevant social services.

## Returns

A JSON array of search results:

```json
[
  {
    "title": "Page title",
    "url": "https://example.org",
    "snippet": "Brief description from the search result"
  }
]
```

## Notes

- Returns up to 8 results per query.
- Uses DuckDuckGo as the search backend.
