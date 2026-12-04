"""Command-line interface: start a triage run, then resume it from another process.

    uv run triage fixtures
    uv run triage run --fixture fixture-01
    uv run triage run --file my-submission.json
    uv run triage show --thread-id <id>
    uv run triage resume --thread-id <id> --decision approved --decided-by you@example.com
    uv run triage resume --thread-id <id> --decision rejected --note "Handling it myself."
    uv run triage resume --thread-id <id> --decision edited --edited-payload '{"folder": "ideas"}'

``run`` drives the graph until it pauses at ``human_approval``, prints the
proposal, and exits. ``resume`` is a separate process: it rebuilds the graph,
loads the paused thread from Postgres, and finishes it with your decision.
That two-process split is the whole point: the pause lives in the database,
not in memory.

In the TypeScript app this job belongs to ``lib/triage-runner.ts`` and the
operator dashboard. That file also writes ``triage_runs`` and audit-log rows.
This CLI does not; the thread id is a fresh uuid instead of a
``triage_runs.id``. It does port two of the runner's 2026-12-04 guardrails:

* ``run`` reports a degraded run (an LLM node fell back to its fail-soft
  default, ``fail_soft.py``) instead of presenting it as healthy (W2).
* ``resume`` claims the thread before it resumes, so only one decision ever
  runs, and records who decided (``claims.py``; W4 and the approver record).

Standard output carries the results. Logs (including dry-run notices) go to
standard error.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from triage_agent._compat import now_iso
from triage_agent.claims import Claim, ClaimStore, resolve_decider
from triage_agent.env import execute_enabled, load_dotenv_file
from triage_agent.fail_soft import FailSoftNode, failed_soft_nodes
from triage_agent.fixtures import (
    find_fixture,
    fixture_to_raw_submission,
    load_fixtures,
    raw_submission_from_json,
)
from triage_agent.idempotency import action_idempotency_key
from triage_agent.schemas import ApprovalDecisionInput, RawSubmission, WireModel

logger = logging.getLogger("triage")


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def _wire(value: Any) -> Any:
    return value.to_wire() if isinstance(value, WireModel) else value


def _gate_line() -> str:
    if execute_enabled():
        return "execute gate: TRIAGE_EXECUTE=true (approved actions WILL write and send)"
    return "execute gate: TRIAGE_EXECUTE is off (approved actions are dry runs)"


def _config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


def _load_submission(args: argparse.Namespace) -> RawSubmission:
    if args.fixture:
        return fixture_to_raw_submission(find_fixture(args.fixture))
    data = json.loads(Path(args.file).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("The JSON file must hold one object.")
    return raw_submission_from_json(data)


def cmd_fixtures(_: argparse.Namespace) -> int:
    for fixture in load_fixtures():
        print(f"{fixture.id}  {fixture.source:<14} expected={fixture.expectedCategory}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from triage_agent.checkpointer import close_checkpointer, make_memory_checkpointer
    from triage_agent.graph import build_triage_graph, get_compiled_triage_graph

    raw = _load_submission(args)
    thread_id = args.thread_id or str(uuid.uuid4())
    config = _config(thread_id)

    try:
        graph = (
            build_triage_graph(make_memory_checkpointer())
            if args.memory
            else get_compiled_triage_graph()
        )
        graph.invoke({"raw_submission": raw}, config)
        snapshot = graph.get_state(config)
    finally:
        if not args.memory:
            close_checkpointer()

    interrupts = [i.value for task in snapshot.tasks for i in task.interrupts]
    degraded = degraded_nodes(snapshot.values)
    if degraded:
        logger.error("[triage] run degraded run=%s nodes=%s", thread_id, ",".join(degraded))
    print(f"thread_id: {thread_id}")
    print(f"submission: {raw.submission_id} ({raw.product_slug})")
    print(f"paused at: {', '.join(snapshot.next) or '(not paused)'}")
    print(_degraded_line(degraded))
    kind = "memory (this pause dies with the process)" if args.memory else "postgres"
    print(f"checkpointer: {kind}")
    print(_gate_line())
    print("approval request:")
    _print_json(interrupts[0] if interrupts else None)
    if not args.memory and "human_approval" in snapshot.next:
        print()
        print("Resume from a new process with one of:")
        print(f"  uv run triage resume --thread-id {thread_id} --decision approved")
        print(f'  uv run triage resume --thread-id {thread_id} --decision rejected --note "..."')
    return 0


def degraded_nodes(values: dict[str, Any]) -> list[FailSoftNode]:
    """LLM nodes that fell back to their fail-soft default in this thread."""
    return failed_soft_nodes(values.get("classification"), values.get("proposed_action"))


def _degraded_line(degraded: list[FailSoftNode]) -> str:
    # The TypeScript runner skips its heartbeat and writes a `degraded` audit
    # row here; this port has neither, so it says so on the screen.
    if not degraded:
        return "degraded: no"
    return (
        f"degraded: yes ({', '.join(degraded)} fell back to a fail-soft default; "
        "this is not the agent's own answer)"
    )


def _postgres_claim_store() -> ClaimStore:
    from triage_agent.checkpointer import get_checkpointer_pool
    from triage_agent.claims import PostgresClaimStore

    return PostgresClaimStore(get_checkpointer_pool())


def cmd_show(args: argparse.Namespace) -> int:
    from triage_agent.checkpointer import close_checkpointer
    from triage_agent.graph import get_compiled_triage_graph

    try:
        snapshot = get_compiled_triage_graph().get_state(_config(args.thread_id))
        claim = _postgres_claim_store().get(args.thread_id) if snapshot.values else None
    finally:
        close_checkpointer()
    if not snapshot.values:
        print(f"No checkpoint for thread {args.thread_id!r}.", file=sys.stderr)
        return 1
    print(f"thread_id: {args.thread_id}")
    print(f"next: {', '.join(snapshot.next) or '(finished)'}")
    print(_degraded_line(degraded_nodes(snapshot.values)))
    print("decision record:")
    _print_json(claim.to_wire() if claim is not None else None)
    if claim is not None and snapshot.values.get("execution") is None:
        # Same case as the TypeScript dashboard's "Approved, but not finished".
        print(
            f"warning: decided ({claim.decision}) but no result was recorded, so the action "
            "may or may not have happened. It cannot be decided again, so nothing runs "
            "twice. Check by hand."
        )
    _print_json({key: _wire(value) for key, value in snapshot.values.items()})
    return 0


def _decision_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Build and validate the resume value BEFORE it reaches the graph.

    In LangGraph Python a resume value that fails inside the node stays
    attached to the thread and is replayed on the next resume (see
    tests/test_interrupt_resume.py). Validating here keeps a typo from
    sticking. The TypeScript ``resumeRun`` validates first too.
    """
    decision: dict[str, Any] = {"decision": args.decision}
    if args.edited_payload is not None:
        decision["editedPayload"] = json.loads(args.edited_payload)
    if args.note is not None:
        decision["operatorNote"] = args.note
    ApprovalDecisionInput.model_validate(decision)
    return decision


class DecisionRefused(RuntimeError):
    """The thread cannot be decided: no checkpoint, not paused, or already claimed."""


def decide(
    graph: Any,
    store: ClaimStore,
    thread_id: str,
    decision: dict[str, Any],
    decided_by: str | None,
) -> tuple[Any, Claim]:
    """Claim the thread, then resume it with ``decision``. Port of ``resumeRun``.

    ``graph`` is a compiled triage graph. Returns the final state snapshot
    and the claim. Raises ``DecisionRefused`` without resuming anything when
    the thread cannot be decided.
    """
    config = _config(thread_id)
    snapshot = graph.get_state(config)
    if not snapshot.values:
        raise DecisionRefused(f"No checkpoint for thread {thread_id!r}.")
    # Same gate as resumeRun in the TypeScript app: only a thread that is
    # still waiting at the approval step can be decided.
    if "human_approval" not in snapshot.next:
        shown = ", ".join(snapshot.next) or "finished"
        raise DecisionRefused(
            f"Thread {thread_id!r} is not waiting for approval (next: {shown}). "
            "It cannot be decided again."
        )

    # Atomic claim (W4). The check above is a read; two decisions can both
    # pass it. The claim lets exactly one go on, before anything runs. A
    # thread that dies mid-execute keeps its claim, so it cannot be decided
    # again and text twice.
    proposed = snapshot.values.get("proposed_action")
    action = proposed.type if proposed is not None else "no_action"
    rejecting = decision["decision"] == "rejected"
    claim = Claim(
        thread_id=thread_id,
        decision=decision["decision"],
        decided_by=resolve_decider(decided_by),
        action=action,
        idempotency_key=None if rejecting else action_idempotency_key(thread_id, action),
        claimed_at=now_iso(),
    )
    if not store.claim(claim):
        raise DecisionRefused(
            f"Thread {thread_id!r} was already decided by another request; "
            "it cannot be decided again."
        )

    graph.invoke(Command(resume=decision), config)
    return graph.get_state(config), claim


def cmd_resume(args: argparse.Namespace) -> int:
    from triage_agent.checkpointer import close_checkpointer
    from triage_agent.graph import get_compiled_triage_graph

    decision = _decision_from_args(args)
    try:
        graph = get_compiled_triage_graph()
        final, claim = decide(
            graph, _postgres_claim_store(), args.thread_id, decision, args.decided_by
        )
    except DecisionRefused as err:
        print(str(err), file=sys.stderr)
        return 1
    finally:
        close_checkpointer()

    values = final.values
    print(f"thread_id: {args.thread_id}")
    print("resumed from: postgres checkpoint")
    print(f"next: {', '.join(final.next) or '(finished)'}")
    print(_gate_line())
    proposed = values.get("proposed_action")
    _print_json(
        {
            "proposedActionType": proposed.type if proposed is not None else None,
            "decidedBy": claim.decided_by,
            "approval": _wire(values.get("approval")),
            "execution": _wire(values.get("execution")),
        }
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="triage", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("fixtures", help="List the fixture submissions.").set_defaults(func=cmd_fixtures)

    run = sub.add_parser("run", help="Run one submission until it pauses for approval.")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture", help="Fixture id, e.g. fixture-01.")
    source.add_argument(
        "--file", help="Path to a JSON submission (fixture shape or RawSubmission)."
    )
    run.add_argument("--thread-id", help="Thread id to use (default: a new uuid).")
    run.add_argument(
        "--memory",
        action="store_true",
        help="Use the in-memory checkpointer. No database needed; nothing can be resumed later.",
    )
    run.set_defaults(func=cmd_run)

    show = sub.add_parser("show", help="Print a thread's saved state.")
    show.add_argument("--thread-id", required=True)
    show.set_defaults(func=cmd_show)

    resume = sub.add_parser("resume", help="Resume a paused thread with a decision.")
    resume.add_argument("--thread-id", required=True)
    resume.add_argument("--decision", required=True, choices=["approved", "rejected", "edited"])
    resume.add_argument("--edited-payload", help="JSON object that replaces the proposal payload.")
    resume.add_argument("--note", help="Operator note.")
    resume.add_argument(
        "--decided-by",
        help=(
            "Who is deciding (for example an email). Recorded with the claim. "
            "Without it the record says the identity is unknown."
        ),
    )
    resume.set_defaults(func=cmd_resume)
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv_file()
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stderr)
    args = build_parser().parse_args(argv)
    try:
        code: int = args.func(args)
    except Exception as err:
        print(f"error: {type(err).__name__}: {err}", file=sys.stderr)
        return 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
