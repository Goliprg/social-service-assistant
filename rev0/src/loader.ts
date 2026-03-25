import { readFileSync, readdirSync } from "fs";
import { join } from "path";
import Anthropic from "@anthropic-ai/sdk";

const ROOT = new URL("..", import.meta.url).pathname;

export function loadFile(relativePath: string): string {
  return readFileSync(join(ROOT, relativePath), "utf-8");
}

export function loadAllInFolder(folder: string): Record<string, string> {
  const dir = join(ROOT, folder);
  const files: Record<string, string> = {};
  for (const file of readdirSync(dir)) {
    if (file.endsWith(".md")) {
      const name = file.replace(".md", "");
      files[name] = readFileSync(join(dir, file), "utf-8");
    }
  }
  return files;
}

export function buildSystemPrompt(): string {
  const agentMd = loadFile("AGENT.md");
  const skills = loadAllInFolder("skills");

  const skillsBlock = Object.entries(skills)
    .map(([name, content]) => `### Skill: ${name}\n${content}`)
    .join("\n\n");

  return [agentMd, skillsBlock].join("\n\n---\n\n");
}

export function buildToolDefinitions(): Anthropic.Tool[] {
  const toolFiles = loadAllInFolder("tools");
  const tools: Anthropic.Tool[] = [];

  for (const [name, content] of Object.entries(toolFiles)) {
    tools.push(parseToolMd(name, content));
  }

  return tools;
}

function parseToolMd(name: string, content: string): Anthropic.Tool {
  // Extract description (first paragraph after the heading)
  const lines = content.split("\n");
  const descLine = lines.find(
    (l) => l.trim() && !l.startsWith("#") && !l.startsWith("-") && !l.startsWith("|")
  );
  const description = descLine?.trim() || name;

  // Build input schema from the Parameters section
  const schemas: Record<string, Anthropic.Tool["input_schema"]> = {
    categorize: {
      type: "object",
      properties: {
        categories: {
          type: "array",
          items: { type: "string" },
          description:
            "1-3 category keys: housing, food, healthcare, employment, financial, legal, childcare, disability, education, crisis",
        },
        summary: {
          type: "string",
          description: "One-sentence summary of the user's core need",
        },
        location: {
          type: "string",
          description: "User's location if mentioned, or null",
          nullable: true,
        },
      },
      required: ["categories", "summary"],
    },
    web_search: {
      type: "object",
      properties: {
        query: {
          type: "string",
          description: "Search query to find relevant social services",
        },
      },
      required: ["query"],
    },
    display_results: {
      type: "object",
      properties: {
        summary: {
          type: "string",
          description: "Brief summary of situation and findings",
        },
        categories: {
          type: "array",
          items: { type: "string" },
          description: "Matched category names",
        },
        services: {
          type: "array",
          items: {
            type: "object",
            properties: {
              name: { type: "string" },
              description: { type: "string" },
              url: { type: "string" },
              contact: { type: "string" },
              category: { type: "string" },
            },
            required: ["name", "description", "url", "category"],
          },
          description: "List of services found",
        },
      },
      required: ["summary", "categories", "services"],
    },
  };

  return {
    name,
    description,
    input_schema: schemas[name] || { type: "object", properties: {} },
  };
}
