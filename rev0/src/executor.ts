import { search, SafeSearchType } from "duck-duck-scrape";

export async function executeTool(
  name: string,
  input: Record<string, any>,
  onStatus: (msg: string) => void
): Promise<{ result: string; done: boolean }> {
  switch (name) {
    case "categorize": {
      const { categories, summary, location } = input;
      onStatus(
        `Categorized: ${categories.join(", ")}${location ? ` | Location: ${location}` : ""}`
      );
      onStatus(`Summary: ${summary}`);
      return {
        result: JSON.stringify({
          status: "ok",
          categories,
          summary,
          location: location || null,
        }),
        done: false,
      };
    }

    case "web_search": {
      const query = input.query as string;
      onStatus(`Searching: "${query}"`);
      try {
        const results = await search(query, {
          safeSearch: SafeSearchType.MODERATE,
        });
        const items = results.results.slice(0, 8).map((r) => ({
          title: r.title,
          url: r.url,
          snippet: r.description,
        }));
        return { result: JSON.stringify(items), done: false };
      } catch (err) {
        return {
          result: JSON.stringify([
            { title: "Search error", url: "", snippet: String(err) },
          ]),
          done: false,
        };
      }
    }

    case "display_results": {
      // Return the structured data — the runner will format it
      return { result: JSON.stringify({ status: "displayed" }), done: true };
    }

    default:
      return {
        result: JSON.stringify({ error: `Unknown tool: ${name}` }),
        done: false,
      };
  }
}
