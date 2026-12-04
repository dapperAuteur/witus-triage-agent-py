"""Node behavior with a scripted fake model. No network, no keys, no database."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig

from tests.conftest import IOGuard
from tests.fakes import FakeStructuredChatModel, classification_answer, scripted_model
from triage_agent.nodes import enrich as enrich_module
from triage_agent.nodes.classify import CLASSIFY_FAILSOFT_PREFIX, classify
from triage_agent.nodes.enrich import derive_tenure, enrich
from triage_agent.nodes.execute import execute
from triage_agent.nodes.log_rejection import log_rejection
from triage_agent.nodes.propose import build_context, propose
from triage_agent.schemas import (
    Approval,
    Classification,
    Enrichment,
    PastSubmissionSummary,
    ProductStatus,
    ProposedAction,
    RawSubmission,
    TriageCategory,
)
from triage_agent.state import TriageState
from triage_agent.tools import get_product_status as gps_module
from triage_agent.tools import search_past_submissions as sps_module
from triage_agent.tools.draft_reply import FAILSOFT_DRAFT

# ---------------------------------------------------------------- classify


def test_classify_returns_structured_classification(use_model: Any, raw: RawSubmission) -> None:
    fake: FakeStructuredChatModel = use_model()
    update = classify({"raw_submission": raw})
    result = update["classification"]
    assert isinstance(result, Classification)
    assert result.category == "support_question"
    assert fake.titles_called() == ["classify_submission"]


def test_classify_sends_the_typescript_user_message(use_model: Any, raw: RawSubmission) -> None:
    fake: FakeStructuredChatModel = use_model()
    classify({"raw_submission": raw})
    system, human = fake.calls[0].messages
    assert system.type == "system"
    assert str(system.content).startswith("You are the triage classifier for WitUS Inbox")
    assert human.content == (
        "Product: flashlearnai\n"
        "Form type: contact-form\n"
        "Priority flag: normal\n"
        "\n"
        "Submission text:\n"
        "How do I reset my review streak? I missed a couple of days."
    )


def test_classify_fail_soft_on_model_error(use_model: Any, raw: RawSubmission) -> None:
    use_model(FakeStructuredChatModel(answers={"classify_submission": RuntimeError("503 down")}))
    result = classify({"raw_submission": raw})["classification"]
    assert result is not None
    assert result.category == "other"
    assert result.confidence == 0
    assert result.rationale == f"{CLASSIFY_FAILSOFT_PREFIX} 503 down"


def test_classify_fail_soft_on_invalid_model_output(use_model: Any, raw: RawSubmission) -> None:
    use_model(
        FakeStructuredChatModel(
            answers={"classify_submission": classification_answer(confidence=0.5) | {"x": 1}}
        )
    )
    assert classify({"raw_submission": raw})["classification"] is not None
    use_model(FakeStructuredChatModel(answers={"classify_submission": {"category": "nope"}}))
    result = classify({"raw_submission": raw})["classification"]
    assert result is not None
    assert result.rationale.startswith(CLASSIFY_FAILSOFT_PREFIX)


def test_classify_fail_soft_with_no_keys_uses_real_factory(raw: RawSubmission) -> None:
    # No fake model and no env: the real factory resolves "google" (the
    # no-key default, same as TypeScript) and fails on the missing key.
    result = classify({"raw_submission": raw})["classification"]
    assert result is not None
    assert result.category == "other"
    assert "GEMINI_API_KEY" in result.rationale


# ---------------------------------------------------------------- enrich


@pytest.mark.parametrize(
    ("count", "tenure"),
    [(0, "new"), (1, "returning"), (2, "returning"), (3, "longtime"), (5, "longtime")],
)
def test_derive_tenure(count: int, tenure: str) -> None:
    assert derive_tenure(count) == tenure


def test_enrich_degrades_to_neutral_without_database(raw: RawSubmission, guard: IOGuard) -> None:
    update = enrich({"raw_submission": raw})
    assert update["enrichment"] == Enrichment(
        past_submissions=[], product_status="green", customer_tenure="new"
    )
    assert guard.db_attempts == []  # failed on the missing URL, before connecting


def test_enrich_uses_both_tools(monkeypatch: pytest.MonkeyPatch, raw: RawSubmission) -> None:
    seen: dict[str, Any] = {}

    def fake_search(data: sps_module.SearchPastSubmissionsInput) -> list[PastSubmissionSummary]:
        seen["search"] = data
        return [
            PastSubmissionSummary(id=f"id-{i}", summary=f"s{i}", date="2026-11-01T00:00:00.000Z")
            for i in range(3)
        ]

    def fake_status(data: gps_module.GetProductStatusInput) -> ProductStatus:
        seen["status"] = data
        return ProductStatus(status="yellow", note="1 bug report(s)")

    monkeypatch.setattr(sps_module, "run_search_past_submissions", fake_search)
    monkeypatch.setattr(gps_module, "run_get_product_status", fake_status)

    enrichment = enrich({"raw_submission": raw})["enrichment"]
    assert enrichment is not None
    assert enrichment.product_status == "yellow"
    assert enrichment.customer_tenure == "longtime"
    assert len(enrichment.past_submissions) == 3
    assert seen["search"].contactEmail == "rosa.lim@example.com"
    assert seen["search"].limit == 5
    assert seen["search"].excludeSubmissionId == "test-submission"
    assert seen["status"].productSlug == "flashlearnai"


def test_enrich_skips_search_when_no_email(
    monkeypatch: pytest.MonkeyPatch, raw: RawSubmission
) -> None:
    def must_not_search(data: Any) -> Any:
        raise AssertionError("search must not run without an email")

    monkeypatch.setattr(sps_module, "run_search_past_submissions", must_not_search)
    monkeypatch.setattr(
        gps_module,
        "run_get_product_status",
        lambda data: ProductStatus(status="red", note="3 bug reports"),
    )
    no_email = raw.model_copy(update={"contact_email": None})
    enrichment = enrich({"raw_submission": no_email})["enrichment"]
    assert enrichment is not None
    assert enrichment.product_status == "red"
    assert enrichment.customer_tenure == "new"
    assert enrich_module.derive_tenure(0) == "new"


# ---------------------------------------------------------------- propose


def base_state(
    raw: RawSubmission, classification: Classification, enrichment: Enrichment
) -> TriageState:
    return {"raw_submission": raw, "classification": classification, "enrichment": enrichment}


def test_propose_without_classification_is_no_action(raw: RawSubmission) -> None:
    proposed = propose({"raw_submission": raw})["proposed_action"]
    assert proposed is not None
    assert proposed.type == "no_action"
    assert proposed.reasoning == "No classification available; cannot propose an action."


def test_propose_draft_calls_draft_reply_tool(
    use_model: Any, raw: RawSubmission, classification: Classification, enrichment: Enrichment
) -> None:
    fake: FakeStructuredChatModel = use_model(scripted_model(action="draft_for_human"))
    proposed = propose(base_state(raw, classification, enrichment))["proposed_action"]
    assert proposed is not None
    assert proposed.type == "draft_for_human"
    assert proposed.payload == {
        "draft": "Hi Rosa, here is how streaks work. The WitUS team",
        "citations": [],
        "tone": "friendly",
    }
    assert fake.titles_called() == ["propose_action", "draft_reply"]
    draft_human = fake.calls[1].messages[1].content
    assert draft_human == (
        "Product: flashlearnai\n"
        "Category: support_question\n"
        "Requested tone: friendly\n"
        "Background context: Customer tenure: new. Product status: green.\n"
        "\n"
        "Submission to reply to:\n"
        "How do I reset my review streak? I missed a couple of days."
    )


def test_propose_billing_reply_is_apologetic(
    use_model: Any, raw: RawSubmission, enrichment: Enrichment
) -> None:
    use_model(scripted_model(category="billing_issue", action="auto_reply"))
    billing = Classification(category="billing_issue", confidence=1, rationale="Charged twice.")
    proposed = propose(base_state(raw, billing, enrichment))["proposed_action"]
    assert proposed is not None
    assert proposed.payload["tone"] == "apologetic"


def test_propose_draft_failure_is_a_placeholder_not_a_crash(
    use_model: Any, raw: RawSubmission, classification: Classification, enrichment: Enrichment
) -> None:
    use_model(
        FakeStructuredChatModel(
            answers={
                "propose_action": {"type": "auto_reply", "reasoning": "Simple."},
                "draft_reply": RuntimeError("429 rate limited"),
            }
        )
    )
    proposed = propose(base_state(raw, classification, enrichment))["proposed_action"]
    assert proposed is not None
    assert proposed.type == "auto_reply"
    assert proposed.payload["draft"] == FAILSOFT_DRAFT
    assert proposed.payload["citations"] == ["draft_reply error: 429 rate limited"]


@pytest.mark.parametrize(
    ("action", "payload"),
    [
        (
            "escalate_sms",
            {
                "message": "WitUS triage: billing_issue on flashlearnai needs attention.",
                "reason": "Scripted reasoning.",
            },
        ),
        (
            "file_in_kb",
            {"folder": "support_question", "suggestedTags": ["support_question", "flashlearnai"]},
        ),
        ("mark_spam", {}),
        ("no_action", {}),
    ],
)
def test_propose_payloads_are_built_in_code(
    use_model: Any,
    raw: RawSubmission,
    classification: Classification,
    enrichment: Enrichment,
    action: str,
    payload: dict[str, Any],
) -> None:
    fake: FakeStructuredChatModel = use_model(scripted_model(action=action))
    if action == "escalate_sms":
        # Only billing_issue and abuse may text the operator (W3).
        classification = classification.model_copy(update={"category": "billing_issue"})
    proposed = propose(base_state(raw, classification, enrichment))["proposed_action"]
    assert proposed is not None
    assert proposed.type == action
    assert proposed.payload == payload
    assert fake.titles_called() == ["propose_action"]


def test_propose_context_block_matches_typescript_format(
    raw: RawSubmission, enrichment: Enrichment
) -> None:
    state = base_state(
        raw,
        Classification(category="bug_report", confidence=1, rationale="It crashes."),
        enrichment,
    )
    assert build_context(state) == (
        "Product: flashlearnai\n"
        "Priority flag: normal\n"
        "Classification: bug_report (confidence 1) — It crashes.\n"
        "Product status: green\n"
        "Customer tenure: new\n"
        "Past submissions: 0\n"
        "\n"
        "Submission text:\n"
        "How do I reset my review streak? I missed a couple of days."
    )


def test_propose_fail_soft(
    use_model: Any, raw: RawSubmission, classification: Classification, enrichment: Enrichment
) -> None:
    use_model(FakeStructuredChatModel(answers={"propose_action": RuntimeError("boom")}))
    proposed = propose(base_state(raw, classification, enrichment))["proposed_action"]
    assert proposed is not None
    assert proposed.type == "no_action"
    assert proposed.reasoning == "Proposal failed; defaulted to no_action. boom"


# ---------------------------------------------------------------- execute


def exec_state(
    raw: RawSubmission,
    action: ProposedAction | None,
    approval: Approval | None,
    category: TriageCategory = "billing_issue",
) -> TriageState:
    return {
        "raw_submission": raw,
        "classification": Classification(category=category, confidence=0.9, rationale="r"),
        "proposed_action": action,
        "approval": approval,
    }


APPROVED = Approval(decision="approved", decided_at="t")
RUN_CONFIG: RunnableConfig = {"configurable": {"thread_id": "run-1"}}


def test_execute_without_proposal_fails(raw: RawSubmission) -> None:
    execution = execute(exec_state(raw, None, APPROVED), RUN_CONFIG)["execution"]
    assert execution is not None
    assert execution.result == "failed"
    assert execution.error_message == "No proposed action to execute."


@pytest.mark.parametrize(
    "action",
    [
        ProposedAction(
            type="file_in_kb", payload={"folder": "f", "suggestedTags": ["a"]}, reasoning="x"
        ),
        ProposedAction(type="mark_spam", payload={}, reasoning="x"),
        ProposedAction(type="draft_for_human", payload={"draft": "d"}, reasoning="x"),
        ProposedAction(type="auto_reply", payload={"draft": "d"}, reasoning="x"),
        ProposedAction(type="no_action", payload={}, reasoning="x"),
    ],
    ids=lambda a: a.type,
)
def test_execute_succeeds_as_dry_run(
    raw: RawSubmission, action: ProposedAction, guard: IOGuard
) -> None:
    execution = execute(exec_state(raw, action, APPROVED), RUN_CONFIG)["execution"]
    assert execution is not None
    assert execution.result == "success", execution.error_message
    assert guard.db_attempts == []
    assert guard.http_attempts == []


def test_execute_escalate_sms_dry_run_is_not_a_success(raw: RawSubmission, guard: IOGuard) -> None:
    action = ProposedAction(
        type="escalate_sms", payload={"message": "m", "reason": "r"}, reasoning="x"
    )
    execution = execute(exec_state(raw, action, APPROVED), RUN_CONFIG)["execution"]
    assert execution is not None
    assert execution.result == "failed"
    assert execution.delivery == "dry_run"
    assert execution.error_message == 'Dry run: no text was sent (TRIAGE_EXECUTE is not "true").'
    assert guard.http_attempts == []


def test_execute_uses_edited_payload(monkeypatch: pytest.MonkeyPatch, raw: RawSubmission) -> None:
    from triage_agent.tools import tag_and_file as taf

    seen: list[taf.TagAndFileInput] = []

    def record(data: taf.TagAndFileInput) -> taf.TagAndFileResult:
        seen.append(data)
        return taf.TagAndFileResult(success=True, dryRun=True)

    monkeypatch.setattr(taf, "run_tag_and_file", record)
    action = ProposedAction(
        type="file_in_kb", payload={"folder": "orig", "suggestedTags": ["o"]}, reasoning="x"
    )
    edited = Approval(
        decision="edited",
        edited_payload={"folder": "ideas", "suggestedTags": [1, True]},
        decided_at="t",
    )
    execute(exec_state(raw, action, edited), RUN_CONFIG)
    assert seen[-1].folder == "ideas"
    assert seen[-1].tags == ["1", "true"]  # String(x) for non-strings, as in TypeScript

    # An edited payload of {} still replaces the original (JS: {} is truthy).
    empty_edit = Approval(decision="edited", edited_payload={}, decided_at="t")
    execute(exec_state(raw, action, empty_edit), RUN_CONFIG)
    assert seen[-1].folder == "uncategorized"
    assert seen[-1].tags == []

    # "approved" ignores any editedPayload.
    approved_with_payload = Approval(
        decision="approved", edited_payload={"folder": "ignored"}, decided_at="t"
    )
    execute(exec_state(raw, action, approved_with_payload), RUN_CONFIG)
    assert seen[-1].folder == "orig"


def test_execute_escalation_failure_is_recorded(
    monkeypatch: pytest.MonkeyPatch, raw: RawSubmission
) -> None:
    from triage_agent.tools import escalate_sms as esc

    monkeypatch.setattr(
        esc,
        "run_escalate_sms",
        lambda data: esc.EscalateSmsResult(
            success=False, status="failed", detail="mta-500", dryRun=False
        ),
    )
    action = ProposedAction(type="escalate_sms", payload={}, reasoning="why")
    execution = execute(exec_state(raw, action, APPROVED), RUN_CONFIG)["execution"]
    assert execution is not None
    assert execution.result == "failed"
    assert execution.error_message == "SMS escalation failed (mta-500)"


def test_log_rejection_records_clean_terminal_state(raw: RawSubmission) -> None:
    execution = log_rejection({"raw_submission": raw})["execution"]
    assert execution is not None
    assert execution.result == "success"
    assert execution.executed_at.endswith("Z")
