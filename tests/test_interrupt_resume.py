"""Interrupt and resume with the in-memory checkpointer, across a rebuilt graph.

The TypeScript repo's graph test proves the same two paths against Postgres
and a live model. Here the model is scripted and the checkpointer is in
memory, so it runs anywhere. Each resume uses a NEW compiled graph object
that shares only the checkpointer, the closest an in-process test gets to
"a different process picked it up". The real two-process run against
Postgres is in ``test_live_postgres.py``.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import ValidationError

from tests.conftest import IOGuard
from tests.fakes import scripted_model
from triage_agent.checkpointer import make_memory_checkpointer, make_serializer
from triage_agent.graph import build_triage_graph
from triage_agent.idempotency import action_idempotency_key
from triage_agent.schemas import (
    Approval,
    Classification,
    Enrichment,
    Execution,
    PastSubmissionSummary,
    ProposedAction,
    RawSubmission,
)


def config() -> RunnableConfig:
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def test_pauses_at_human_approval_with_nothing_executed(
    use_model: Any, raw: RawSubmission, guard: IOGuard
) -> None:
    fake = scripted_model(action="file_in_kb")
    use_model(fake)
    saver = make_memory_checkpointer()
    cfg = config()
    graph = build_triage_graph(saver)

    result = graph.invoke({"raw_submission": raw}, cfg)

    snapshot = graph.get_state(cfg)
    assert snapshot.next == ("human_approval",)
    assert snapshot.values["proposed_action"].type == "file_in_kb"
    assert snapshot.values.get("approval") is None
    assert snapshot.values.get("execution") is None
    assert fake.titles_called() == ["classify_submission", "propose_action"]
    # The interrupt carries the TypeScript-shaped approval request.
    request = result["__interrupt__"][0].value
    assert request["kind"] == "approval_request"
    assert set(request) == {"kind", "classification", "enrichment", "proposedAction"}
    assert request["enrichment"] == {
        "pastSubmissions": [],
        "productStatus": "green",
        "customerTenure": "new",
    }
    assert guard.db_attempts == []


@pytest.mark.parametrize(
    ("category", "action", "decision", "terminal"),
    [
        ("support_question", "file_in_kb", {"decision": "approved"}, "execute"),
        ("billing_issue", "escalate_sms", {"decision": "approved"}, "execute"),
        (
            "spam",
            "mark_spam",
            {"decision": "rejected", "operatorNote": "Handling manually."},
            "log_rejection",
        ),
        (
            "feature_request",
            "file_in_kb",
            {"decision": "edited", "editedPayload": {"folder": "ideas"}},
            "execute",
        ),
    ],
)
def test_resume_on_a_rebuilt_graph(
    use_model: Any,
    raw: RawSubmission,
    guard: IOGuard,
    category: str,
    action: str,
    decision: dict[str, Any],
    terminal: str,
) -> None:
    fake = scripted_model(category=category, action=action)
    use_model(fake)
    saver = make_memory_checkpointer()
    cfg = config()
    build_triage_graph(saver).invoke({"raw_submission": raw}, cfg)

    # A brand-new compiled graph; only the checkpointer is shared.
    resumed = build_triage_graph(saver)
    final = resumed.invoke(Command(resume=decision), cfg)

    assert resumed.get_state(cfg).next == ()
    approval = final["approval"]
    assert isinstance(approval, Approval)
    assert approval.decision == decision["decision"]
    assert approval.operator_note == decision.get("operatorNote")
    assert approval.edited_payload == decision.get("editedPayload")
    assert approval.decided_at.endswith("Z")
    execution = final["execution"]
    assert isinstance(execution, Execution)
    if action == "escalate_sms":
        # TRIAGE_EXECUTE is off: a text that was not sent is never a success
        # (W5). The idempotency key comes from the thread id, which LangGraph
        # hands the execute node in its config (W4).
        assert execution.result == "failed"
        assert execution.delivery == "dry_run"
        thread_id = cfg["configurable"]["thread_id"]
        assert execution.idempotency_key == action_idempotency_key(thread_id, "escalate_sms")
    else:
        assert execution.result == "success"
    # Nodes before the interrupt did not run again on resume.
    assert fake.titles_called() == ["classify_submission", "propose_action"]
    # Dry run: no database or SMS call was attempted on the way through.
    assert guard.db_attempts == []
    assert guard.http_attempts == []
    history = [s.next for s in resumed.get_state_history(cfg)]
    assert (terminal,) in history


def test_rejection_never_reaches_execute(
    monkeypatch: pytest.MonkeyPatch, use_model: Any, raw: RawSubmission
) -> None:
    from triage_agent import graph as graph_module

    use_model(scripted_model(action="mark_spam"))
    saver = make_memory_checkpointer()
    cfg = config()
    build_triage_graph(saver).invoke({"raw_submission": raw}, cfg)

    def explode(state: Any) -> Any:
        raise AssertionError("execute must not run on rejection")

    monkeypatch.setattr(graph_module, "execute", explode)
    final = build_triage_graph(saver).invoke(Command(resume={"decision": "rejected"}), cfg)
    assert final["approval"].decision == "rejected"


def test_invalid_resume_value_raises_and_thread_stays_paused(
    use_model: Any, raw: RawSubmission
) -> None:
    """A bad resume value is sticky in LangGraph Python. Pinned on purpose.

    Observed on 2026-12-01: with langgraph 1.2.25 (Python), after a resume
    value fails validation inside ``human_approval``, a second
    ``Command(resume=...)`` on the same thread replays the FIRST (bad) value
    and fails again. LangGraph JS 1.3.0 (the TypeScript agent's version)
    accepts the new value instead; a scratch script confirmed it. That is why
    the CLI validates the decision before it resumes, the same way
    ``resumeRun`` does in the TypeScript app. If a LangGraph upgrade changes
    this, this test fails and the README note should be updated.
    """
    use_model(scripted_model())
    saver = make_memory_checkpointer()
    cfg = config()
    build_triage_graph(saver).invoke({"raw_submission": raw}, cfg)

    graph = build_triage_graph(saver)
    with pytest.raises(ValidationError):
        graph.invoke(Command(resume={"decision": "maybe"}), cfg)
    assert graph.get_state(cfg).next == ("human_approval",)

    # The bad value is replayed on the next resume.
    with pytest.raises(ValidationError):
        graph.invoke(Command(resume={"decision": "approved"}), cfg)

    # Recovery: write a fresh checkpoint as if `propose` just finished, run to
    # the interrupt again, then resume with a valid decision.
    graph.update_state(cfg, None, as_node="propose")
    graph.invoke(None, cfg)
    assert graph.get_state(cfg).next == ("human_approval",)
    final = graph.invoke(Command(resume={"decision": "approved"}), cfg)
    assert final["execution"].result == "success"


def test_threads_are_isolated(use_model: Any, raw: RawSubmission) -> None:
    use_model(scripted_model())
    saver = make_memory_checkpointer()
    a, b = config(), config()
    graph = build_triage_graph(saver)
    graph.invoke({"raw_submission": raw}, a)
    graph.invoke({"raw_submission": raw}, b)
    graph.invoke(Command(resume={"decision": "approved"}), a)
    assert graph.get_state(a).next == ()
    assert graph.get_state(b).next == ("human_approval",)


def test_serializer_round_trips_state_models_without_warnings(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    serde = make_serializer()
    samples = [
        RawSubmission(
            submission_id="s",
            product_slug="p",
            form_type="f",
            submitted_at="t",
            body="b",
            priority="high",
        ),
        Classification(category="spam", confidence=0.5, rationale="r"),
        Enrichment(
            past_submissions=[PastSubmissionSummary(id="i", summary="s", date="d")],
            product_status="red",
            customer_tenure="longtime",
        ),
        ProposedAction(type="mark_spam", payload={"k": [1, "two"]}, reasoning="r"),
        Approval(decision="edited", edited_payload={"a": 1}, operator_note="n", decided_at="t"),
        Execution(executed_at="t", result="failed", error_message="e"),
    ]
    with caplog.at_level(logging.WARNING):
        for sample in samples:
            loaded = serde.loads_typed(serde.dumps_typed(sample))
            assert type(loaded) is type(sample)
            assert loaded == sample
    assert not [r for r in caplog.records if "unregistered" in r.getMessage()]
