# witus-triage-agent-py

A Python port of the agent core of the WitUS Inbox triage agent.

The production agent is TypeScript and lives in
[`../witus-triage-agent`](../witus-triage-agent). It reads a form
submission from a WitUS product, sorts it into a category, looks up some
context, and proposes one action. Then it stops and waits for a person to
say yes or no. Only after that does it act.

This repo rebuilds that core in Python with LangGraph:

- the same graph, with the same six nodes and the same edges;
- the same prompts and tool descriptions, word for word (a test checks this);
- the same data shapes, as pydantic models with the same field names;
- the same five tools with the same SQL;
- the same seven model providers and fallback chain;
- the same pause for human approval, saved in Postgres so it survives a
  restart;
- the same guardrails the TypeScript agent added on 2026-12-04 (see
  "Guardrails" below).

The Next.js app, sign-in, the operator dashboard, and the webhook stay in
the TypeScript repo. This is the agent part only.

## How the graph works

```
START -> classify -> enrich -> propose -> human_approval
                                               |
                          approved / edited ---+--- rejected
                               |                       |
                            execute              log_rejection
                               |                       |
                              END                     END
```

- **classify** asks the model for a category, a confidence, and a reason.
- **enrich** runs two read-only tools: past submissions from the same email,
  and the product's health (green, yellow, or red).
- **propose** asks the model for one action type, then builds the action's
  details in plain code. Reply actions call the `draft_reply` tool.
- **human_approval** calls `interrupt()`. The graph stops here and the
  checkpointer saves everything.
- A person resumes the thread with `approved`, `edited`, or `rejected`.
- **execute** runs the approved action. **log_rejection** records a no.

Every model call is "fail-soft". If the model is down or a key is missing,
the node returns a safe default (`other`, or `no_action`) instead of
crashing. A run like that still reaches the pause, but the CLI marks it
`degraded: yes`, because the operator is looking at a default, not the
agent's answer.

## Safety defaults

These are on unless you turn them off on purpose.

1. **Nothing writes or sends without `TRIAGE_EXECUTE=true`.** The two tools
   with side effects are `tag_and_file` (updates a row) and `escalate_sms`
   (sends a text). If `TRIAGE_EXECUTE` is anything except exactly `true`,
   they log what they would have done and stop. They do not even open a
   connection. This gate comes from the
   [SDK port](../witus-triage-agent-sdk); the TypeScript agent does not have
   it.
2. **A person approves first.** `execute` only runs after the
   `human_approval` pause is resumed with `approved` or `edited`.
3. **Read-only tools really are read-only.** They open READ ONLY
   transactions, so Postgres refuses any write from them.
4. **Use a database of this repo's own.** Python and TypeScript LangGraph
   both create tables named `checkpoints`, `checkpoint_writes`,
   `checkpoint_blobs`, and `checkpoint_migrations`. They run different
   migration lists (10 steps in langgraph-checkpoint-postgres 3.2.1 for
   Python, 5 in @langchain/langgraph-checkpoint-postgres 1.0.1 in the
   TypeScript repo) and save state in different formats. Do not point this
   repo's checkpointer at the TypeScript agent's database.
5. **Tests are offline.** The test suite clears every agent setting and
   anything that looks like a credential, turns tracing off, and blocks
   database connections and every HTTP request. It needs no keys.

## Guardrails

The TypeScript agent fixed these gaps on 2026-12-04 (its task 21, found by
the Guardrail Lab). This port has the same fixes.

1. **The fallback chain keeps structured output (W2).** Each provider's model
   gets structured output first, then the models are chained. If the first
   provider fails or answers in the wrong shape, the next one's parsed
   answer is used.
2. **A fail-soft run is marked degraded (W2).** `triage run` and
   `triage show` print `degraded: yes (classify, propose ...)` when a node
   fell back to its default. The check is `fail_soft.failed_soft_nodes`.
3. **Only billing and abuse can text the operator (W3).** If the model picks
   `escalate_sms` for any other category, `propose` turns it into
   `draft_for_human` and says why in the reasoning. `execute` refuses an
   `escalate_sms` for any other category too, so an old or edited
   checkpoint cannot send one.
4. **One key per text (W4).** `execute` makes an idempotency key from the
   thread id and the action and sends it as `X-Request-Id`. The SMS provider
   refuses a second send with the same key. With no thread id, nothing is
   sent.
5. **A text counts only with a receipt (W5).** A send is a success only when
   the provider returns a message id. A dry run (no key, or `TRIAGE_EXECUTE`
   off) is `failed` with `delivery: "dry_run"`, never `success`. A provider
   duplicate (409) is `success` with `delivery: "duplicate"` and no new text.
6. **One decision per thread.** `triage resume` claims the thread before it
   resumes, with one insert into a `triage_decision_claims` table in the
   checkpointer's database. If two decisions race, one wins and the other is
   refused before anything runs. A thread that crashes after its claim
   cannot be decided again.
7. **Who decided is recorded.** `triage resume --decided-by you@example.com`
   stores the name with the claim. Without it, the record says
   `unknown: no session identity at decision time`, the same words as the
   TypeScript runner.

## Quick start

You need [uv](https://docs.astral.sh/uv/). uv installs Python for you.

```bash
cd witus-triage-agent-py
uv sync                               # makes .venv and installs everything
git config core.hooksPath .githooks   # repo rule: no commits on main
uv run pytest                         # offline tests, no keys needed
uv run triage fixtures                # list the 25 sample submissions
```

Try a run with no database. This uses the in-memory checkpointer, so the
pause cannot be resumed later:

```bash
uv run triage run --fixture fixture-05 --memory
```

To get real answers instead of the fail-soft defaults, copy `.env.example`
to `.env`, set `TRIAGE_LLM_PROVIDER`, and add that provider's key.

## Postgres without Docker

The durable pause needs a Postgres database. Any of these work.

**Homebrew (macOS):**

```bash
brew install postgresql@16
brew services start postgresql@16
createdb -E UTF8 -T template0 triage_py
```

**Postgres.app (macOS):** install it from postgresapp.com, click
Initialize, then run `createdb -E UTF8 -T template0 triage_py` from its
command-line tools.

**A throwaway server in a folder** (what this repo's own tests used). It
listens on TCP port 5434 so it does not touch a server on 5432:

```bash
initdb -D /tmp/triage-pg -A trust -U postgres
pg_ctl -D /tmp/triage-pg -o "-p 5434 -k ''" -l /tmp/triage-pg/pg.log start
createdb -h localhost -p 5434 -U postgres -E UTF8 -T template0 triage_py
# when you are done:
pg_ctl -D /tmp/triage-pg stop
```

Then set the URL in `.env`. This line is an example; use your own host,
port, and user:

```bash
STORAGE_DATABASE_URL_UNPOOLED=postgresql://postgres@localhost:5434/triage_py
```

The checkpointer makes its own tables the first time it runs. If you also
want the read-only tools to query real tables, load the schema and set
`STORAGE_DATABASE_URL`:

```bash
psql -h localhost -p 5434 -U postgres -d triage_py -f sql/local-schema.sql
```

A note on encodings: a server made with `initdb` under the C locale uses
SQL_ASCII by default. This port asks for UTF8 on every connection, so it
works either way. (Before that fix, a resumed thread on a SQL_ASCII database
was saved under the wrong thread id. The live test covers both encodings.)

## CLI walkthrough: pause in one process, resume in another

`triage run` drives the graph to the approval pause, prints the proposal,
and exits. `triage resume` is a new process. It loads the paused thread from
Postgres and finishes it.

The output below is real. It was produced on 2026-12-01 against a local
Postgres 14 server, with **no API keys set**, so classify and propose took
their fail-soft paths. That is expected: this run proves the pause and the
resume, not the model. The stderr line about `STORAGE_DATABASE_URL` is
enrich falling back because only the checkpointer URL was set.

Process 1:

```
$ uv run triage run --fixture fixture-04
[enrich] degraded to neutral enrichment: Missing required environment variable: STORAGE_DATABASE_URL. Copy .env.example to .env and fill it in.
thread_id: 5610e70c-7f15-4c9f-b71a-5c8e27b481fa
submission: fixture-04 (work-witus)
paused at: human_approval
checkpointer: postgres
execute gate: TRIAGE_EXECUTE is off (approved actions are dry runs)
approval request:
{
  "kind": "approval_request",
  "classification": {
    "category": "other",
    "confidence": 0,
    "rationale": "Classification failed; defaulted to \"other\". Missing required environment variable: GEMINI_API_KEY. Copy .env.example to .env and fill it in."
  },
  "enrichment": {
    "pastSubmissions": [],
    "productStatus": "green",
    "customerTenure": "new"
  },
  "proposedAction": {
    "type": "no_action",
    "payload": {},
    "reasoning": "Proposal failed; defaulted to no_action. Missing required environment variable: GEMINI_API_KEY. Copy .env.example to .env and fill it in."
  }
}

Resume from a new process with one of:
  uv run triage resume --thread-id 5610e70c-7f15-4c9f-b71a-5c8e27b481fa --decision approved
  uv run triage resume --thread-id 5610e70c-7f15-4c9f-b71a-5c8e27b481fa --decision rejected --note "..."
```

Process 2, a separate command:

```
$ uv run triage resume --thread-id 5610e70c-7f15-4c9f-b71a-5c8e27b481fa --decision rejected --note "Handling the refund myself."
thread_id: 5610e70c-7f15-4c9f-b71a-5c8e27b481fa
resumed from: postgres checkpoint
next: (finished)
execute gate: TRIAGE_EXECUTE is off (approved actions are dry runs)
{
  "proposedActionType": "no_action",
  "approval": {
    "decision": "rejected",
    "operatorNote": "Handling the refund myself.",
    "decidedAt": "2026-12-02T03:35:48.799Z"
  },
  "execution": {
    "executedAt": "2026-12-02T03:35:48.801Z",
    "result": "success"
  }
}
```

Since 2026-12-04, `run` and `show` also print a `degraded:` line, `show`
prints the decision record, and `resume` adds a `decidedBy` field. The
transcript above is from before that change and does not show them.

Deciding the same thread twice is refused, as in the TypeScript app:

```
$ uv run triage resume --thread-id 5610e70c-7f15-4c9f-b71a-5c8e27b481fa --decision approved
Thread '5610e70c-7f15-4c9f-b71a-5c8e27b481fa' is not waiting for approval (next: finished). It cannot be decided again.
```

Other commands:

```bash
uv run triage show --thread-id <id>          # print a thread's saved state
uv run triage run --file my-submission.json  # fixture-shaped or RawSubmission JSON
uv run triage resume --thread-id <id> --decision edited --edited-payload '{"folder": "ideas"}'
uv run triage resume --thread-id <id> --decision approved --decided-by you@example.com
```

## Tests

```bash
uv run pytest                    # offline suite
uv run ruff check . && uv run ruff format --check .
uv run mypy                      # strict
```

On 2026-12-04 the offline suite printed `234 passed, 3 skipped` (the three
skips are the live Postgres tests).

The offline suite covers graph wiring and routing, schema parity, the
prompts and tool descriptions (read straight from the TypeScript files when
that repo is next to this one), every node with a scripted fake model, the dry-run gate, the
read-only tools' SQL, the model factory and fallback chain, the guardrails
above, settings, the CLI, the parity script's failure paths, and pause and
resume on the in-memory checkpointer across a rebuilt graph.

Offline is the default. The TypeScript suite switched to the same rule on
2026-12-04 and opts in to live tests with `TRIAGE_LIVE_TESTS=1`. This repo
has no live model tests, so it keeps its own opt-in for its one live test,
shown next.

The live test runs against a **local** throwaway Postgres only. It refuses
any other host and is skipped unless you set the URL:

```bash
TRIAGE_TEST_DATABASE_URL=postgresql://postgres@localhost:5434/triage_py \
  uv run pytest -m live_postgres -v
```

It runs the CLI as two separate processes (pause, then resume), then a third
to read the finished thread back. It also creates the `triage_decision_claims`
table and writes one claim row. It also resumes with a fresh connection
pool, and checks the read-only tools and the READ ONLY guard against
`sql/local-schema.sql`.

## Parity with the TypeScript agent

**Code parity:** as of 2026-12-04 this port matches TypeScript `main` at
`f305fcb` (the merge of `bundle/guardrail-gaps-2026-12-04`). The prompt,
tool-description, schema, and fail-soft tests read that checkout's files and
pass. That is a check of the code, not a new model run: the last live run is
the 2026-12-01 result below.

```bash
uv run python scripts/parity.py --provider mistral
```

This runs fixtures 1 to 5 through both agents on one pinned provider and
writes a table to `docs/parity/parity-output.md`. The TypeScript side runs
that repo's own node functions through its own `tsx`, so this repo needs no
Node packages.

- Without a provider, or without the provider's key, it stops with exit
  code 2 and writes nothing.
- The TypeScript side loads keys from `../witus-triage-agent/.env.local`.
  Keys in your shell or in this repo's `.env` win over that file.
- By default neither side gets a database, so `enrich` gives the same
  neutral result on both. `--with-db` lets each side use its configured
  database. If that is the production triage database, the read-only tools
  will query it.
- A fail-soft answer is shown as an error and never counted as agreement.

**First result (2026-12-02 UTC, run 2026-12-01 Eastern):** this live run
predates the 2026-12-04 guardrail changes (the propose prompt now limits
`escalate_sms` to billing and abuse). On Gemini
(`gemini-2.5-flash` on both sides, no fallback, no database), both agents gave
the same category and the same action on all 5 fixtures, and all 5
categories matched the fixture's expected category. The full table is in
[`docs/parity/parity-output.md`](docs/parity/parity-output.md), and the raw
outputs are beside it.

Five cases is a smoke test, not an accuracy measure. Two runs on the free
Gemini tier first failed on rate limits, so use `--delay 20` there. A
Mistral run on the same day got a 429 on every call from the provider, so
it produced no results.

## TypeScript to Python file map

| TypeScript (`witus-triage-agent`) | Python (this repo) |
|---|---|
| `agent/graph.ts` | `src/triage_agent/graph.py` |
| `agent/state.ts` | `src/triage_agent/state.py` |
| `agent/schemas.ts` | `src/triage_agent/schemas.py` |
| `agent/model.ts` | `src/triage_agent/model.py` |
| `agent/model-config.ts` | `src/triage_agent/model_config.py` |
| `agent/with-fallback.ts` | `src/triage_agent/with_fallback.py` |
| `agent/fail-soft.ts` | `src/triage_agent/fail_soft.py` |
| `agent/idempotency.ts` | `src/triage_agent/idempotency.py` |
| `agent/checkpointer.ts` | `src/triage_agent/checkpointer.py` |
| `agent/nodes/classify.ts` | `src/triage_agent/nodes/classify.py` |
| `agent/nodes/enrich.ts` | `src/triage_agent/nodes/enrich.py` |
| `agent/nodes/propose.ts` | `src/triage_agent/nodes/propose.py` |
| `agent/nodes/humanApproval.ts` | `src/triage_agent/nodes/human_approval.py` |
| `agent/nodes/execute.ts` | `src/triage_agent/nodes/execute.py` |
| `agent/nodes/logRejection.ts` | `src/triage_agent/nodes/log_rejection.py` |
| `agent/tools/draftReply.ts` | `src/triage_agent/tools/draft_reply.py` |
| `agent/tools/escalateSms.ts` | `src/triage_agent/tools/escalate_sms.py` |
| `agent/tools/getProductStatus.ts` | `src/triage_agent/tools/get_product_status.py` |
| `agent/tools/searchPastSubmissions.ts` | `src/triage_agent/tools/search_past_submissions.py` |
| `agent/tools/tagAndFile.ts` | `src/triage_agent/tools/tag_and_file.py` |
| `lib/settings.ts` (read path only) | `src/triage_agent/settings.py` |
| `lib/env.ts` (agent variables only) | `src/triage_agent/env.py` |
| `lib/sms.ts` | `src/triage_agent/sms.py` |
| `db/client.ts` | `src/triage_agent/db.py` |
| `db/schema.ts` and `db/migrations/` (agent tables) | `sql/local-schema.sql` |
| `lib/triage-runner.ts` (start and resume, without its DB bookkeeping) | `src/triage_agent/cli.py` |
| `lib/triage-runner.ts` atomic claim and `decidedBy` audit field | `src/triage_agent/claims.py` |
| `flattenPayloadToBody` in `lib/triage-runner.ts` | `src/triage_agent/fixtures.py` |
| (no TS file: `withStructuredOutput` options) | `src/triage_agent/structured.py` |
| (no TS file: JS formatting rules) | `src/triage_agent/_compat.py` |
| `__tests__/agent/*.test.ts`, `__tests__/lib/*.test.ts` | `tests/` |
| `__tests__/setup.ts` (offline guard) | `tests/conftest.py` |
| `__tests__/fixtures/submissions.json` | `tests/fixtures/submissions.json` (byte-identical) |
| SDK port `scripts/parity.ts`, `parity-langgraph-runner.ts` | `scripts/parity.py`, `scripts/parity_langgraph_runner.ts` |

State field names: `rawSubmission` is `raw_submission` and `proposedAction`
is `proposed_action` in Python. The other four keep their names. Inside each
model, Python attributes are snake_case (`submission_id`), but every model
reads and writes JSON with the TypeScript names (`submissionId`). Tool
arguments keep the TypeScript names exactly (`contactEmail`,
`excludeSubmissionId`), because those are the names a model would see.

## Differences from the TypeScript agent

Behavior that is the same is not listed. Everything here was found by
reading both code bases or by running something, and is noted where it
came from.

**Scope**

- Only the agent core is ported. Not ported: the Next.js routes, sign-in,
  the dashboard, the Inbox webhook, the waitlist, writing `app_settings`,
  OpenTelemetry spans, Sentry, the Better Stack heartbeat, and the 25-case
  accuracy eval behind `EVAL.md`.
- `lib/triage-runner.ts` also writes `submission`, `triage_runs`, and
  audit-log rows. The CLI does not. Its thread id is a new uuid, not a
  `triage_runs.id`.
- The runner's 2026-12-04 guardrails are ported in this shape instead:
  - The atomic claim is an insert into `triage_decision_claims` (in the
    checkpointer's database), not a conditional update of `triage_runs`.
    That row also holds `decided_by`, which the TypeScript runner writes
    to its `claimed`, `executed`, `rejected`, and `failed` audit rows.
  - The approver comes from `--decided-by`, not a signed-in session.
  - A degraded run is printed (`degraded: yes`) and logged. The TypeScript
    runner also skips its Better Stack heartbeat and writes a `degraded`
    audit row; this port has neither a heartbeat nor an audit table, so
    there is nothing to skip.
  - The dashboard's "Needs attention" badge and "Approved, but not
    finished" card become lines in `triage show`.

**Safety additions**

- The `TRIAGE_EXECUTE` gate, and a `dryRun` field in the two mutating tools'
  results (both from the SDK port). When the gate stops a text,
  `escalate_sms` reports `status: "dry_run"` and `success: false`, the same
  as the SMS layer's own dry run, so `execute` records it as `failed`.
- READ ONLY transactions for the read-only tools and the settings read.

**Library differences, found while building**

- **Fallback chain.** In LangChain JS, `withFallbacks()` returns an object
  without `withStructuredOutput`, so with `TRIAGE_FALLBACK_PROVIDERS` set,
  every classify and propose call failed soft. The SDK port reported this on
  2026-08-05, and the TypeScript agent fixed it on 2026-12-04 (W2) by
  applying structured output to each model first. In LangChain Python the
  old order worked, because the fallback wrapper passes
  `with_structured_output` through, but this port now uses the TypeScript
  order too. `tests/test_model.py` shows it with fake models.
- **Config in a node.** LangGraph only hands a node its run config (where
  the thread id lives) if the `config` parameter's type is one it knows.
  With `from __future__ import annotations`, langgraph 1.2.25 sees the text
  `"RunnableConfig | None"`, does not accept it, warns, and passes nothing.
  So `execute` takes `config: RunnableConfig` with no default. The
  TypeScript node takes `config?`. Found while porting W4 on 2026-12-04.
- **A bad resume value sticks in LangGraph Python.** With langgraph 1.2.25,
  if a resume value fails inside `human_approval`, the next resume on that
  thread replays the old bad value. A scratch script showed LangGraph JS
  1.3.0 takes the new value instead. The CLI checks the decision before it
  resumes (the TypeScript `resumeRun` does too), and a test pins the Python
  behavior and shows a recovery path (`update_state(..., as_node="propose")`).
- **Token limit field.** For Cerebras, OpenRouter, and Together, LangChain
  JS sends `max_tokens`. LangChain Python would send
  `max_completion_tokens`. This port sends `max_tokens` through
  `extra_body`, to match.
- **Structured-output names.** LangChain JS takes the function name as an
  option. Python takes it from the schema title, so each schema sets its
  title to the same name (`classify_submission`, `propose_action`,
  `draft_reply`). The default method per provider was checked in both
  installed libraries and is the same: tool calling for Anthropic and
  Mistral, JSON schema for Google, Ollama, and the OpenAI-compatible hosts.
  The exact JSON schema text sent to a provider comes from pydantic instead
  of Zod, so small details such as titles can differ.
- **Text encoding.** Every connection asks for UTF8 (see the Postgres
  section). The TypeScript `pg` driver was not tested on a SQL_ASCII
  database.
- **Connections.** The tools open one short connection per call instead of
  sharing a pool, because the CLI is short-lived. The checkpointer pool is
  1 to 3 connections (the TypeScript pool has a max of 3).

**Small formatting details**

- Timestamps are written the JavaScript way (`2026-12-02T03:35:48.799Z`),
  a confidence of 1 prints as `1` not `1.0`, and non-string tags are turned
  into text the way JavaScript's `String()` does. These are matched on
  purpose in `_compat.py`.
- The 140-character summary cut counts Python characters. JavaScript counts
  UTF-16 units, so text with emoji can be cut at a slightly different spot.
- Error text differs where it comes from a library or this repo (for
  example the missing-variable message points to `.env.example`).
- Environment variables are read fresh on every call instead of being cached
  once. `.env` is loaded only by the CLI and the parity script.
- `send_sms` has a 15 second timeout. The TypeScript `fetch` call has none.

**Same on purpose, worth knowing**

- With no keys at all, the provider defaults to `google` and fails on the
  missing `GEMINI_API_KEY`, exactly as the TypeScript settings code does.
- The Cerebras model id is copied as is. The SDK port reported on
  2026-08-05 that it returned MODEL_NOT_FOUND.

## Repo layout

```
src/triage_agent/       the agent (graph, state, schemas, nodes/, tools/, model factory, CLI)
tests/                  pytest; fakes.py holds the scripted chat model
tests/fixtures/         submissions.json, byte-identical to both sibling repos
scripts/parity.py       Python vs TypeScript on 5 fixtures
sql/local-schema.sql    the tables the tools read, for a local database
```

## License

MIT, same as the sibling agents.
