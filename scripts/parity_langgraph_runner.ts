/**
 * TypeScript side of the parity run. Spawned by scripts/parity.py:
 *
 *   <ts-repo>/node_modules/.bin/tsx --tsconfig <generated tsconfig> \
 *     scripts/parity_langgraph_runner.ts <in.json> <out.json> <ts-repo>
 *
 * Modeled on witus-triage-agent-sdk/scripts/parity-langgraph-runner.ts. It
 * imports the TypeScript agent's classify / enrich / propose node functions
 * and runs them in graph order per submission. It skips the graph compile
 * and the Postgres checkpointer: parity only needs the proposal, which is
 * complete before the human_approval interrupt.
 *
 * This file imports only Node built-ins at the top. Everything else
 * (dotenv, the agent's nodes) is loaded from the TypeScript repo itself, so
 * this repo needs no node_modules.
 *
 * Environment, set by parity.py:
 *   PARITY_PROVIDER     the provider to pin (no fallback chain)
 *   PARITY_WITH_DB      "true" keeps STORAGE_DATABASE_URL; anything else
 *                       removes it so enrich degrades to neutral, same as
 *                       the Python side
 *   PARITY_DELAY_MS     pause between submissions (free tiers rate-limit)
 *   PARITY_SKIP_DOTENV  "true" skips loading <ts-repo>/.env.local (test hook)
 */
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const KEY_FOR_PROVIDER: Record<string, string | null> = {
  anthropic: "ANTHROPIC_API_KEY",
  google: "GEMINI_API_KEY",
  ollama: null,
  cerebras: "CEREBRAS_API_KEY",
  openrouter: "OPENROUTER_API_KEY",
  mistral: "MISTRAL_API_KEY",
  together: "TOGETHER_API_KEY",
};

type NodeFn = (state: unknown) => Promise<Record<string, unknown>>;

async function main(): Promise<void> {
  const [inPath, outPath, repo] = process.argv.slice(2);
  if (!inPath || !outPath || !repo) {
    throw new Error("usage: parity_langgraph_runner.ts <in.json> <out.json> <ts-repo>");
  }

  if (process.env.PARITY_SKIP_DOTENV !== "true") {
    const requireFromRepo = createRequire(join(repo, "package.json"));
    const dotenv = requireFromRepo("dotenv") as {
      config: (opts: { path: string; quiet?: boolean }) => unknown;
    };
    dotenv.config({ path: join(repo, ".env.local"), quiet: true });
  }

  const provider = process.env.PARITY_PROVIDER ?? "";
  if (!(provider in KEY_FOR_PROVIDER)) {
    console.error(`[langgraph] unknown PARITY_PROVIDER "${provider}"`);
    process.exit(2);
  }
  // Pin one provider and turn off the fallback chain (the SDK port found
  // that withFallbacks() drops withStructuredOutput in LangChain JS).
  process.env.TRIAGE_LLM_PROVIDER = provider;
  process.env.TRIAGE_FALLBACK_PROVIDERS = "";
  if (process.env.PARITY_WITH_DB !== "true") {
    delete process.env.STORAGE_DATABASE_URL;
    delete process.env.STORAGE_DATABASE_URL_UNPOOLED;
  }
  const keyName = KEY_FOR_PROVIDER[provider];
  if (keyName && !process.env[keyName]) {
    console.error(
      `[langgraph] ${keyName} is not set for provider "${provider}". ` +
        `Add it to ${join(repo, ".env.local")} or export it, then re-run.`,
    );
    process.exit(3);
  }

  const nodeUrl = (rel: string) => pathToFileURL(join(repo, rel)).href;
  const { classify } = (await import(nodeUrl("agent/nodes/classify.ts"))) as {
    classify: NodeFn;
  };
  const { enrich } = (await import(nodeUrl("agent/nodes/enrich.ts"))) as { enrich: NodeFn };
  const { propose } = (await import(nodeUrl("agent/nodes/propose.ts"))) as { propose: NodeFn };
  const { activeModelId } = (await import(nodeUrl("agent/model.ts"))) as {
    activeModelId: () => Promise<string>;
  };

  const submissions = JSON.parse(readFileSync(inPath, "utf8")) as Array<{
    submissionId: string;
  }>;
  const delayMs = Number(process.env.PARITY_DELAY_MS ?? "0");
  const results: Array<Record<string, unknown>> = [];
  let first = true;
  for (const rawSubmission of submissions) {
    if (!first && delayMs > 0) await new Promise((r) => setTimeout(r, delayMs));
    first = false;
    console.error(`[langgraph] triaging ${rawSubmission.submissionId}...`);
    try {
      const state: Record<string, unknown> = {
        rawSubmission,
        classification: undefined,
        enrichment: undefined,
        proposedAction: undefined,
        approval: undefined,
        execution: undefined,
      };
      Object.assign(state, await classify(state));
      Object.assign(state, await enrich(state));
      Object.assign(state, await propose(state));
      results.push({
        submissionId: rawSubmission.submissionId,
        classification: state.classification,
        proposedAction: state.proposedAction,
      });
    } catch (err) {
      results.push({
        submissionId: rawSubmission.submissionId,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  writeFileSync(
    outPath,
    JSON.stringify({ provider, modelId: await activeModelId(), results }, null, 2),
  );
  // The agent's db client may hold a pg pool open; exit explicitly.
  process.exit(0);
}

main().catch((err: unknown) => {
  console.error(err);
  process.exit(1);
});
