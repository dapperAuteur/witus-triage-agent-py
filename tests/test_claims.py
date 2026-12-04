"""One decision per thread, and who made it (W4 claim, approver record).

Port of the TypeScript ``__tests__/lib/triage-runner-claim.test.ts`` and
``triage-runner-approver.test.ts``, against ``cli.decide`` with the in-memory
checkpointer and claim store. The Postgres claim store is checked with a fake
pool; the live test runs it for real.
"""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from tests.fakes import scripted_model
from triage_agent import cli
from triage_agent.checkpointer import make_memory_checkpointer
from triage_agent.claims import (
    CLAIM_SQL,
    UNKNOWN_DECIDER,
    Claim,
    MemoryClaimStore,
    PostgresClaimStore,
    resolve_decider,
)
from triage_agent.graph import build_triage_graph
from triage_agent.idempotency import action_idempotency_key
from triage_agent.schemas import RawSubmission
from triage_agent.tools import tag_and_file as taf


@pytest.fixture
def filings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each time execute files the submission (a dry-run stand-in)."""
    seen: list[str] = []

    def record(data: taf.TagAndFileInput) -> taf.TagAndFileResult:
        seen.append(data.folder)
        return taf.TagAndFileResult(success=True, dryRun=True)

    monkeypatch.setattr(taf, "run_tag_and_file", record)
    return seen


def paused_thread(use_model: Any, raw: RawSubmission) -> tuple[Any, str]:
    use_model(scripted_model(action="file_in_kb"))
    graph = build_triage_graph(make_memory_checkpointer())
    thread_id = str(uuid.uuid4())
    graph.invoke({"raw_submission": raw}, {"configurable": {"thread_id": thread_id}})
    return graph, thread_id


def test_decide_claims_records_the_approver_and_finishes(
    use_model: Any, raw: RawSubmission, filings: list[str]
) -> None:
    graph, thread_id = paused_thread(use_model, raw)
    store = MemoryClaimStore()
    final, claim = cli.decide(
        graph, store, thread_id, {"decision": "approved"}, "operator@example.com"
    )
    assert final.next == ()
    assert final.values["execution"].result == "success"
    assert filings == ["support_question"]
    assert claim.decided_by == "operator@example.com"
    assert claim.decision == "approved"
    assert claim.action == "file_in_kb"
    assert claim.idempotency_key == action_idempotency_key(thread_id, "file_in_kb")
    assert store.get(thread_id) == claim
    assert claim.to_wire()["decidedBy"] == "operator@example.com"


def test_a_finished_thread_cannot_be_decided_again(
    use_model: Any, raw: RawSubmission, filings: list[str]
) -> None:
    graph, thread_id = paused_thread(use_model, raw)
    store = MemoryClaimStore()
    cli.decide(graph, store, thread_id, {"decision": "approved"}, None)
    with pytest.raises(cli.DecisionRefused, match="not waiting for approval"):
        cli.decide(graph, store, thread_id, {"decision": "approved"}, None)
    assert filings == ["support_question"]


def test_a_thread_claimed_by_another_request_is_refused_and_not_resumed(
    use_model: Any, raw: RawSubmission, filings: list[str]
) -> None:
    """The other request won the claim (or died after it): nothing runs here."""
    graph, thread_id = paused_thread(use_model, raw)
    store = MemoryClaimStore()
    other = Claim(
        thread_id=thread_id,
        decision="approved",
        decided_by="someone-else@example.com",
        action="file_in_kb",
        idempotency_key=None,
        claimed_at="2026-12-04T00:00:00.000Z",
    )
    assert store.claim(other)
    with pytest.raises(cli.DecisionRefused, match="already decided by another request"):
        cli.decide(graph, store, thread_id, {"decision": "rejected"}, "me@example.com")
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    assert snapshot.next == ("human_approval",)
    assert filings == []
    assert store.get(thread_id) == other


def test_two_concurrent_decisions_run_the_action_once(
    use_model: Any, raw: RawSubmission, filings: list[str]
) -> None:
    """Both pass the read check before either claims; exactly one goes on."""
    graph, thread_id = paused_thread(use_model, raw)
    both_checked = threading.Barrier(2, timeout=10)

    class SlowStore(MemoryClaimStore):
        def claim(self, claim: Claim) -> bool:
            both_checked.wait()
            return super().claim(claim)

    store = SlowStore()

    def attempt(who: str) -> str:
        try:
            cli.decide(graph, store, thread_id, {"decision": "approved"}, who)
        except cli.DecisionRefused:
            return "refused"
        return "ran"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = sorted(pool.map(attempt, ["a@example.com", "b@example.com"]))
    assert results == ["ran", "refused"]
    assert filings == ["support_question"]


@pytest.mark.parametrize("decided_by", [None, "", "   "])
def test_a_missing_identity_is_recorded_as_unknown(decided_by: str | None) -> None:
    assert resolve_decider(decided_by) == UNKNOWN_DECIDER
    assert UNKNOWN_DECIDER == "unknown: no session identity at decision time"


def test_a_rejection_claims_without_an_idempotency_key(
    use_model: Any, raw: RawSubmission, filings: list[str]
) -> None:
    graph, thread_id = paused_thread(use_model, raw)
    _, claim = cli.decide(
        graph, MemoryClaimStore(), thread_id, {"decision": "rejected"}, "op@example.com"
    )
    assert claim.decision == "rejected"
    assert claim.idempotency_key is None
    assert filings == []


class FakeCursor:
    def __init__(self, row: dict[str, Any] | None) -> None:
        self.row = row

    def fetchone(self) -> dict[str, Any] | None:
        return self.row


class FakeConnection:
    def __init__(self, pool: FakePool) -> None:
        self.pool = pool

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> FakeCursor:
        self.pool.executed.append((sql, params))
        return FakeCursor(self.pool.rows.pop(0) if self.pool.rows else None)

    def __enter__(self) -> FakeConnection:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class FakePool:
    def __init__(self, rows: list[dict[str, Any] | None]) -> None:
        self.rows = rows
        self.executed: list[tuple[str, tuple[Any, ...]]] = []

    def connection(self) -> FakeConnection:
        return FakeConnection(self)


def test_postgres_claim_is_one_conditional_insert() -> None:
    claim = Claim(
        thread_id="t-1",
        decision="approved",
        decided_by="op@example.com",
        action="escalate_sms",
        idempotency_key="abc",
        claimed_at="2026-12-04T00:00:00.000Z",
    )
    # Row 1 answers CREATE TABLE; row 2 is the insert's RETURNING row.
    winner = FakePool([None, {"thread_id": "t-1"}])
    assert PostgresClaimStore(winner).claim(claim) is True  # type: ignore[arg-type]
    create_sql, _ = winner.executed[0]
    insert_sql, params = winner.executed[1]
    assert "CREATE TABLE IF NOT EXISTS triage_decision_claims" in create_sql
    assert insert_sql == CLAIM_SQL
    assert "ON CONFLICT (thread_id) DO NOTHING" in insert_sql
    assert params == ("t-1", "approved", "op@example.com", "escalate_sms", "abc", claim.claimed_at)

    loser = FakePool([None, None])  # the insert returned no row: already claimed
    assert PostgresClaimStore(loser).claim(claim) is False  # type: ignore[arg-type]
