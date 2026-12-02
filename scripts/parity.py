"""Parity run: the same 5 fixture submissions through this agent and the TypeScript one.

    uv run python scripts/parity.py --provider mistral
    uv run python scripts/parity.py --provider anthropic --delay 2
    uv run python scripts/parity.py --provider google --python-only
    uv run python scripts/parity.py --provider mistral --langgraph-from <saved.json>

Modeled on witus-triage-agent-sdk/scripts/parity.ts. For each of the first
five fixtures it records the classification category and the proposed action
type from each side, then writes a comparison table to
``docs/parity/parity-output.md`` plus the raw JSON beside it.

How the two sides are kept comparable:

* Both read the same fixture file (byte-identical copies) and receive the
  exact same RawSubmission JSON, built once here.
* Both are pinned to ONE provider with no fallback chain.
* By default neither side gets a database URL, so ``enrich`` degrades to the
  same neutral result on both. ``--with-db`` keeps whatever URL each side
  is configured with. Read the warning in the README before using it.
* The Python side runs the real compiled graph (in-memory checkpointer) up to
  the approval interrupt. The TypeScript side calls the classify, enrich, and
  propose node functions in order, as the SDK port's runner does, because its
  graph needs a Postgres checkpointer to compile with an interrupt.
* ``TRIAGE_EXECUTE`` is forced to ``false``. Nothing is ever approved here.

Honesty rules built in:

* With no provider, or no key for the chosen provider, the script stops with
  exit code 2 before calling anything and writes no files.
* A fail-soft result (classify's "Classification failed" rationale, propose's
  "Proposal failed" reasoning) is reported as an error, never as an answer,
  and is left out of the agreement counts.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
DEFAULT_TS_REPO = REPO.parent / "witus-triage-agent"
DEFAULT_OUT_DIR = REPO / "docs" / "parity"
PARITY_COUNT = 5
PROPOSE_FAILSOFT_PREFIX = "Proposal failed; defaulted to no_action."


class ParitySetupError(RuntimeError):
    """Missing provider, key, or sibling repo. Nothing was run."""


@dataclass
class SideResult:
    submission_id: str
    category: str | None = None
    action: str | None = None
    error: str | None = None


def classify_failed(classification: dict[str, Any] | None, prefix: str) -> bool:
    if not classification:
        return True
    return str(classification.get("rationale", "")).startswith(prefix)


def to_side_result(row: dict[str, Any], classify_prefix: str) -> SideResult:
    """Turn one raw row into a SideResult, treating fail-soft output as an error."""
    sid = str(row.get("submissionId", "?"))
    if row.get("error"):
        return SideResult(sid, error=str(row["error"]))
    classification = row.get("classification") or {}
    proposed = row.get("proposedAction") or {}
    if classify_failed(classification, classify_prefix):
        return SideResult(sid, error=f"classify fail-soft: {classification.get('rationale')}")
    reasoning = str(proposed.get("reasoning", ""))
    if reasoning.startswith(PROPOSE_FAILSOFT_PREFIX):
        return SideResult(sid, error=f"propose fail-soft: {reasoning}")
    return SideResult(sid, category=classification.get("category"), action=proposed.get("type"))


def check_python_side(provider: str | None) -> str:
    from triage_agent.model_config import PROVIDER_API_KEY_ENV, TRIAGE_PROVIDERS

    if not provider:
        raise ParitySetupError(
            "No provider chosen. Pass --provider (one of "
            f"{', '.join(TRIAGE_PROVIDERS)}) or set TRIAGE_LLM_PROVIDER."
        )
    if provider not in TRIAGE_PROVIDERS:
        raise ParitySetupError(f"Unknown provider {provider!r}.")
    key = PROVIDER_API_KEY_ENV[provider]
    if key and not os.environ.get(key):
        raise ParitySetupError(
            f"{key} is not set, so the Python side cannot call {provider}. "
            f"Put it in this repo's .env (see .env.example) or export it, then re-run. "
            "No parity results were produced."
        )
    return provider


def pin_environment(provider: str, with_db: bool) -> None:
    os.environ["TRIAGE_LLM_PROVIDER"] = provider
    os.environ["TRIAGE_FALLBACK_PROVIDERS"] = ""
    os.environ["TRIAGE_EXECUTE"] = "false"
    if not with_db:
        os.environ.pop("STORAGE_DATABASE_URL", None)
        os.environ.pop("STORAGE_DATABASE_URL_UNPOOLED", None)


def typescript_side_environ(environ: Mapping[str, str]) -> dict[str, str]:
    """The environment handed to the TypeScript runner, minus empty values.

    A `.env` copied from `.env.example` carries `KEY=` lines with nothing after
    them. Passed through, an empty value blocks the real one in the TypeScript
    repo's `.env.local` (dotenv never overrides a variable that is already set)
    and then fails that repo's env check, which rejects empty strings. The
    runner pins the provider, the fallback chain, and the database itself, so
    dropping every empty value is safe.
    """
    return {key: value for key, value in environ.items() if value != ""}


def run_python_side(
    submissions: list[dict[str, Any]], delay: float
) -> tuple[str, list[dict[str, Any]]]:
    from triage_agent.checkpointer import make_memory_checkpointer
    from triage_agent.graph import build_triage_graph
    from triage_agent.model import active_model_id
    from triage_agent.schemas import RawSubmission

    graph = build_triage_graph(make_memory_checkpointer())
    rows: list[dict[str, Any]] = []
    for i, wire in enumerate(submissions):
        if i and delay:
            time.sleep(delay)
        sid = wire["submissionId"]
        print(f"[python] triaging {sid}...", file=sys.stderr)
        try:
            config: Any = {"configurable": {"thread_id": f"parity-{sid}-{time.time_ns()}"}}
            graph.invoke({"raw_submission": RawSubmission.model_validate(wire)}, config)
            values = graph.get_state(config).values
            rows.append(
                {
                    "submissionId": sid,
                    "classification": values["classification"].to_wire(),
                    "proposedAction": values["proposed_action"].to_wire(),
                }
            )
        except Exception as err:
            rows.append({"submissionId": sid, "error": f"{type(err).__name__}: {err}"})
    return active_model_id(), rows


def run_typescript_side(
    submissions: list[dict[str, Any]],
    ts_repo: Path,
    provider: str,
    with_db: bool,
    delay: float,
    out_dir: Path,
) -> dict[str, Any]:
    tsx = ts_repo / "node_modules" / ".bin" / "tsx"
    if not (ts_repo / "agent" / "nodes" / "classify.ts").exists():
        raise ParitySetupError(f"TypeScript agent not found at {ts_repo}. Pass --ts-repo.")
    if not tsx.exists():
        raise ParitySetupError(f"{tsx} is missing. Run `npm install` in {ts_repo} first.")

    in_path = out_dir / "parity-input.json"
    out_path = out_dir / "parity-langgraph.json"
    in_path.write_text(json.dumps(submissions, indent=2), encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp:
        tsconfig = Path(tmp) / "tsconfig.json"
        tsconfig.write_text(
            json.dumps(
                {
                    "extends": str(ts_repo / "tsconfig.json"),
                    "compilerOptions": {
                        "baseUrl": str(ts_repo),
                        "paths": {
                            "@/*": ["./*"],
                            "server-only": ["./__tests__/stubs/empty.ts"],
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        env = {
            **typescript_side_environ(os.environ),
            "PARITY_PROVIDER": provider,
            "PARITY_WITH_DB": "true" if with_db else "false",
            "PARITY_DELAY_MS": str(int(delay * 1000)),
        }
        proc = subprocess.run(
            [
                str(tsx),
                "--tsconfig",
                str(tsconfig),
                str(REPO / "scripts" / "parity_langgraph_runner.ts"),
                str(in_path),
                str(out_path),
                str(ts_repo),
            ],
            cwd=ts_repo,
            env=env,
            timeout=900,
            check=False,
        )
    if proc.returncode == 3:
        raise ParitySetupError(
            "The TypeScript side has no key for this provider (message above). "
            "No parity results were produced."
        )
    if proc.returncode != 0:
        raise RuntimeError(f"TypeScript runner exited with {proc.returncode}")
    data: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
    return data


def render_report(
    fixtures: list[Any],
    provider: str,
    py_model: str,
    ts_model: str | None,
    python: list[SideResult],
    langgraph: list[SideResult] | None,
    with_db: bool,
) -> tuple[str, int]:
    def cell(r: SideResult | None) -> str:
        if r is None:
            return "(not run)"
        if r.error:
            return "error"
        return f"{r.category} -> {r.action}"

    lines = [
        "# Parity run: TypeScript LangGraph agent vs Python port",
        "",
        f"Generated by `scripts/parity.py` on {datetime.now(UTC).isoformat(timespec='seconds')}.",
        "",
        f"- Provider (pinned on both sides, no fallback chain): `{provider}`",
        f"- Python classify model: `{py_model}`",
        f"- TypeScript classify model: `{ts_model or '(not run)'}`",
        f"- Database for enrich: {'each side kept its own URL' if with_db else 'none (neutral)'}",
        "",
        "| # | Fixture | Expected | TypeScript: category -> action "
        "| Python: category -> action | Category match | Action match |",
        "|---|---|---|---|---|---|---|",
    ]
    both = cat_agree = act_agree = errors = 0
    for i, fixture in enumerate(fixtures):
        py = python[i]
        ts = langgraph[i] if langgraph is not None else None
        errors += int(bool(py.error)) + int(bool(ts and ts.error))
        comparable = ts is not None and not py.error and not ts.error
        if comparable and ts is not None:
            both += 1
            cat_agree += int(py.category == ts.category)
            act_agree += int(py.action == ts.action)
            cat = "yes" if py.category == ts.category else "NO"
            act = "yes" if py.action == ts.action else "NO"
        else:
            cat = act = "n/a"
        lines.append(
            f"| {i + 1} | {fixture.id} | {fixture.expectedCategory} | {cell(ts)} | {cell(py)} "
            f"| {cat} | {act} |"
        )
    lines += [
        "",
        f"Comparable rows (both sides produced a real answer): {both} of {len(fixtures)}.",
    ]
    if both:
        lines.append(
            f"Category agreement: {cat_agree}/{both}. Action agreement: {act_agree}/{both}."
        )
    if errors:
        lines.append(
            f"Errors or fail-soft results: {errors}. See the raw JSON files for the messages."
        )
    lines += ["", "Raw outputs: `parity-python.json` and `parity-langgraph.json`.", ""]
    return "\n".join(lines), errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Python vs TypeScript parity on 5 fixtures.")
    parser.add_argument("--provider", help="Provider to pin on both sides.")
    parser.add_argument("--ts-repo", type=Path, default=DEFAULT_TS_REPO)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--with-db", action="store_true", help="Let enrich use each side's DB.")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds between submissions.")
    parser.add_argument("--python-only", action="store_true")
    parser.add_argument("--langgraph-from", type=Path, help="Reuse a saved TypeScript output.")
    parser.add_argument("--no-dotenv", action="store_true", help="Do not load this repo's .env.")
    args = parser.parse_args(argv)

    if not args.no_dotenv:
        from triage_agent.env import load_dotenv_file

        load_dotenv_file(REPO / ".env")

    from triage_agent.fixtures import fixture_to_raw_submission, load_fixtures
    from triage_agent.nodes.classify import CLASSIFY_FAILSOFT_PREFIX

    try:
        provider = check_python_side(args.provider or os.environ.get("TRIAGE_LLM_PROVIDER"))
    except ParitySetupError as err:
        print(f"parity: {err}", file=sys.stderr)
        return 2

    pin_environment(provider, args.with_db)
    fixtures = load_fixtures()[:PARITY_COUNT]
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    submissions = [fixture_to_raw_submission(f, submitted_at=stamp).to_wire() for f in fixtures]

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ts_data: dict[str, Any] | None = None
    try:
        if args.langgraph_from:
            loaded = json.loads(args.langgraph_from.read_text(encoding="utf-8"))
            # The SDK port saved a bare list; this runner saves {modelId, results}.
            ts_data = {"results": loaded} if isinstance(loaded, list) else loaded
        elif not args.python_only:
            ts_data = run_typescript_side(
                submissions, args.ts_repo, provider, args.with_db, args.delay, out_dir
            )
    except ParitySetupError as err:
        print(f"parity: {err}", file=sys.stderr)
        return 2

    py_model, py_rows = run_python_side(submissions, args.delay)
    (out_dir / "parity-python.json").write_text(
        json.dumps({"provider": provider, "modelId": py_model, "results": py_rows}, indent=2),
        encoding="utf-8",
    )

    python = [to_side_result(r, CLASSIFY_FAILSOFT_PREFIX) for r in py_rows]
    langgraph = None
    if ts_data is not None:
        by_id = {r.get("submissionId"): r for r in ts_data.get("results", [])}
        langgraph = [
            to_side_result(
                by_id.get(f.id, {"submissionId": f.id, "error": "missing"}),
                CLASSIFY_FAILSOFT_PREFIX,
            )
            for f in fixtures
        ]

    report, errors = render_report(
        fixtures,
        provider,
        py_model,
        ts_data.get("modelId") if ts_data else None,
        python,
        langgraph,
        args.with_db,
    )
    report_path = out_dir / "parity-output.md"
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Wrote {report_path}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
