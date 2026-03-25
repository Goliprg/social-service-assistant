import Anthropic from "@anthropic-ai/sdk";
import chalk from "chalk";
import { buildSystemPrompt, buildToolDefinitions } from "./loader.js";
import { executeTool } from "./executor.js";

const client = new Anthropic();
const MODEL = "claude-sonnet-4-20250514";

const systemPrompt = buildSystemPrompt();
const tools = buildToolDefinitions();

interface Service {
  name: string;
  description: string;
  url: string;
  contact?: string;
  category: string;
}

function displayResults(input: {
  summary: string;
  categories: string[];
  services: Service[];
}) {
  console.log();
  console.log(chalk.cyan("═".repeat(70)));
  console.log(chalk.cyan.bold("  RESULTS"));
  console.log(chalk.cyan("═".repeat(70)));
  console.log();
  console.log(chalk.white.bold("Summary: ") + input.summary);
  console.log(
    chalk.white.bold("Categories: ") +
      input.categories.map((c) => chalk.magenta(c)).join(", ")
  );

  if (!input.services.length) {
    console.log();
    console.log(
      chalk.yellow("  No services found. Try adding more details or a location.")
    );
  } else {
    console.log();
    for (const [i, svc] of input.services.entries()) {
      console.log(chalk.green.bold(`  ${i + 1}. ${svc.name}`));
      console.log(chalk.white(`     ${svc.description}`));
      if (svc.url) console.log(chalk.blue(`     ${svc.url}`));
      if (svc.contact) console.log(chalk.yellow(`     Contact: ${svc.contact}`));
      console.log(chalk.dim(`     [${svc.category}]`));
      console.log();
    }
  }
  console.log(chalk.cyan("═".repeat(70)));
}

async function run(userInput: string) {
  const messages: Anthropic.MessageParam[] = [
    { role: "user", content: userInput },
  ];

  while (true) {
    const response = await client.messages.create({
      model: MODEL,
      max_tokens: 4096,
      system: systemPrompt,
      tools,
      messages,
    });

    if (response.stop_reason === "end_turn") break;

    const toolBlocks = response.content.filter(
      (b): b is Anthropic.ToolUseBlock => b.type === "tool_use"
    );
    if (!toolBlocks.length) break;

    messages.push({ role: "assistant", content: response.content });

    const toolResults: Anthropic.ToolResultBlockParam[] = [];
    let finished = false;

    for (const block of toolBlocks) {
      // If this is display_results, render it before returning tool result
      if (block.name === "display_results") {
        displayResults(block.input as any);
        finished = true;
      }

      const { result } = await executeTool(
        block.name,
        block.input as Record<string, any>,
        (msg) => console.log(chalk.dim(`  → ${msg}`))
      );

      toolResults.push({
        type: "tool_result",
        tool_use_id: block.id,
        content: result,
      });
    }

    messages.push({ role: "user", content: toolResults });

    if (finished) break;
  }
}

// --- CLI ---

async function main() {
  const query = process.argv.slice(2).join(" ").trim();

  if (!query) {
    console.log(chalk.red("Usage: npx tsx src/runner.ts \"<describe your situation>\""));
    console.log(chalk.dim("Example: npx tsx src/runner.ts \"I need help paying rent in Chicago\""));
    process.exit(1);
  }

  console.log();
  console.log(chalk.blue.bold("Social Support Service Finder"));
  console.log(chalk.dim(`Query: ${query}`));
  console.log();

  try {
    await run(query);
  } catch (err: any) {
    console.log(chalk.red(`Error: ${err.message}`));
    process.exit(1);
  }
}

main();
