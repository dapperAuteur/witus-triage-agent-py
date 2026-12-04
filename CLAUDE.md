# WitUS Triage Agent, Python port (witus-triage-agent-py)

A Python port of the agent core of the production TypeScript triage agent:
the LangGraph graph, its six nodes, the five tools, the Zod schemas (as
pydantic models), the seven-provider model factory, and the durable human
approval gate on a Postgres checkpointer. The Next.js app, auth, dashboard,
and webhook stay in the TypeScript repo. This repo is a study sibling and
portfolio piece, not a replacement for the production agent.

---

## Ecosystem repo identity (don't confuse these)

This repo (`witus-triage-agent-py`, under `claude/lang-chain/`) is **not**
`witus-triage-agent` (the production LangGraph JS agent, its sibling
directory), **not** `witus-triage-agent-sdk` (the Claude Agent SDK port,
also a sibling), and **not** WitUS Inbox (`claude/witus-inbox`), nor the
parent WitUS site (`gemini/witus`). Behavior parity flows one way: read the
TypeScript repo, never edit it from here.

The site **brandanthonymcdonald.com** (BAM's personal portfolio) lives in
`/Users/bam/Code_NOiCloud/ai-builds/claude/bam-landing-page/`, **NOT**
`bam-portfolio`. `/Users/bam/Code_NOiCloud/projects/bam-portfolio/` is the
retired legacy static site. Do not edit, revive, or delete it on Claude's own
initiative. If you are about to write a file under `projects/bam-portfolio/`,
stop and re-read this note: portfolio work goes in `bam-landing-page`.

---

## Stack

- Python 3.12+ (the lockfile is built on 3.13), managed with uv
  (`uv sync`, `uv run ...`). `uv.lock` is committed.
- LangGraph (Python) with `langgraph-checkpoint-postgres`, psycopg 3 and
  psycopg_pool, pydantic v2, LangChain provider packages for Anthropic,
  Google, Ollama, Mistral, and OpenAI-compatible hosts.
- pytest, ruff (lint and format), mypy (strict, pydantic plugin).
- Gates before every commit: `uv run pytest`, `uv run ruff check .`,
  `uv run ruff format --check .`, `uv run mypy`.

## Safety defaults (do not weaken without BAM)

- `TRIAGE_EXECUTE` must be exactly `true` before `tag_and_file` writes or
  `escalate_sms` sends. Anything else is a logged dry run. The dry-run check
  runs before any connection is opened.
- Read-only tools open READ ONLY transactions, so Postgres itself refuses a
  write from them.
- The offline test suite blocks `psycopg.connect`, `httpx.post`, and every
  httpx client request, clears every agent env var and anything
  credential-shaped, and turns tracing off. It needs no database and no API
  key.
- `escalate_sms` texts only for `billing_issue` and `abuse`, sends one
  idempotency key per thread, and counts a text as sent only with a provider
  message id. `triage resume` claims the thread first, so one decision runs.
  Do not loosen these without BAM (they port the TypeScript agent's
  2026-12-04 guardrail fixes).
- The live Postgres test refuses any host but localhost and only runs when
  `TRIAGE_TEST_DATABASE_URL` is set.
- Never point this repo's checkpointer (`STORAGE_DATABASE_URL_UNPOOLED`) at
  the TypeScript agent's database. Both libraries create `checkpoints`,
  `checkpoint_writes`, `checkpoint_blobs`, and `checkpoint_migrations`, but
  they run different migration lists and serialize state differently.
- Never run anything against a production database from this repo. Never
  send an SMS during development.

## Operator-task rule (pointer)

Anytime work here needs BAM to do something outside the editor (API keys,
GitHub repo creation, env vars, dashboard steps), capture it in
`./plans/user-tasks/NN-slug.md` with the blocking detail, and update that
queue's `00-descriptions.md`. Full rule text lives in `gemini/witus/CLAUDE.md`.
Read the canonical ecosystem queue at `gemini/witus/plans/user-tasks/` first
at session start.

## Branch-hygiene rule (pointer)

Three halves, full text in `gemini/witus/CLAUDE.md`:
1. Claude branches, commits, pushes; BAM merges. Never commit on `main`.
   Re-check `git branch --show-current` before every commit. Commit often.
2. BAM merges pushed branches between sessions. Assume prior branches merged
   at session start; beware the silent fast-forward trap mid-session.
3. Keep branches small and single-concern; bundle multiple branches into one
   `bundle/<slug>-YYYY-MM-DD` branch (merged with `--no-ff`, gates green)
   before handoff so BAM does one merge.

Activate the guard once per clone: `git config core.hooksPath .githooks`.

## Plans convention (pointer)

Implementation plans live in `./plans/NN-description.md`. Sub-queues:
`./plans/user-tasks/`, `./plans/bugs/`, `./plans/future/`. `plans/` is
gitignored (local working notes). Full text in `gemini/witus/CLAUDE.md`.

## Citation rule (pointer)

Curriculum, professional, and business writing across the ecosystem uses APA 7
in-line citations with a `## References` section. Code docs and README files
are out of scope. Full text in `gemini/witus/CLAUDE.md`.

## Authoritative-values rule (pointer)

Never assert guessed external values. Here that means: confirm LangGraph and
LangChain behavior against the installed packages (or a scratch script), not
memory, and confirm the TypeScript agent's shapes (schemas, prompts, SQL,
table names) against its code. The prompt tests read the TypeScript source
directly. Full text in `gemini/witus/CLAUDE.md`.

## House style

No em dashes or en dashes in prose (README, this file, docs). No exclamation
points. Plain, short sentences, about a sixth-grade reading level. No
AI-tell vocabulary (see the word list in the SDK port's CLAUDE.md, "House
style"). The prompt strings, tool descriptions, and field descriptions in
`src/` are exempt: they are copied character for character from the
TypeScript agent, dashes included, and `tests/test_prompts.py` checks the
prompts and tool descriptions.
