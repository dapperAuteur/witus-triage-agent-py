"""Schema parity with the Zod schemas: field names, enums, bounds, defaults."""

from __future__ import annotations

from typing import Any, get_args

import pytest
from pydantic import BaseModel, ValidationError

from triage_agent.nodes.classify import ClassifySubmissionOutput
from triage_agent.nodes.propose import ProposeActionOutput
from triage_agent.schemas import (
    ACTION_TYPES,
    TRIAGE_CATEGORIES,
    ActionType,
    Approval,
    ApprovalDecisionInput,
    Classification,
    Enrichment,
    Execution,
    ProposedAction,
    RawSubmission,
    TriageCategory,
)
from triage_agent.tools.draft_reply import DraftReplyInput, DraftReplyOutput
from triage_agent.tools.escalate_sms import EscalateSmsInput
from triage_agent.tools.get_product_status import GetProductStatusInput
from triage_agent.tools.search_past_submissions import SearchPastSubmissionsInput
from triage_agent.tools.tag_and_file import TagAndFileInput


def wire_fields(model: type[BaseModel]) -> list[str]:
    return list(model.model_json_schema(by_alias=True)["properties"])


def test_enums_match_typescript() -> None:
    assert TRIAGE_CATEGORIES == (
        "support_question",
        "bug_report",
        "feature_request",
        "billing_issue",
        "abuse",
        "spam",
        "other",
    )
    assert get_args(TriageCategory) == TRIAGE_CATEGORIES
    assert ACTION_TYPES == (
        "auto_reply",
        "draft_for_human",
        "escalate_sms",
        "file_in_kb",
        "mark_spam",
        "no_action",
    )
    assert get_args(ActionType) == ACTION_TYPES


@pytest.mark.parametrize(
    ("model", "fields"),
    [
        (
            RawSubmission,
            [
                "submissionId",
                "productSlug",
                "formType",
                "submittedAt",
                "body",
                "contactEmail",
                "contactName",
                "priority",
            ],
        ),
        (Classification, ["category", "confidence", "rationale"]),
        (Enrichment, ["pastSubmissions", "productStatus", "customerTenure"]),
        (ProposedAction, ["type", "payload", "reasoning"]),
        (Approval, ["decision", "editedPayload", "operatorNote", "decidedAt"]),
        (ApprovalDecisionInput, ["decision", "editedPayload", "operatorNote"]),
        (
            Execution,
            [
                "executedAt",
                "result",
                "errorMessage",
                "delivery",
                "providerMessageId",
                "idempotencyKey",
            ],
        ),
    ],
)
def test_state_models_use_typescript_field_names_on_the_wire(
    model: type[BaseModel], fields: list[str]
) -> None:
    assert wire_fields(model) == fields


@pytest.mark.parametrize(
    ("model", "fields"),
    [
        (
            SearchPastSubmissionsInput,
            ["contactEmail", "limit", "excludeSubmissionId"],
        ),
        (GetProductStatusInput, ["productSlug"]),
        (TagAndFileInput, ["submissionId", "tags", "folder"]),
        (EscalateSmsInput, ["message", "reason", "idempotencyKey"]),
        (
            DraftReplyInput,
            ["submissionBody", "productSlug", "category", "context", "tone"],
        ),
    ],
)
def test_tool_inputs_match_typescript_argument_names(
    model: type[BaseModel], fields: list[str]
) -> None:
    # by_alias=False: tool schemas have no aliases, so the names a model
    # would see are the attribute names themselves.
    assert list(model.model_json_schema(by_alias=False)["properties"]) == fields


def test_both_spellings_accepted_and_camel_case_emitted() -> None:
    snake = RawSubmission(
        submission_id="s1",
        product_slug="p",
        form_type="f",
        submitted_at="t",
        body="b",
        priority="normal",
    )
    camel = RawSubmission.model_validate(
        {
            "submissionId": "s1",
            "productSlug": "p",
            "formType": "f",
            "submittedAt": "t",
            "body": "b",
            "priority": "normal",
        }
    )
    assert snake == camel
    # Optional fields that were never set are absent, like Zod's .optional().
    assert snake.to_wire() == {
        "submissionId": "s1",
        "productSlug": "p",
        "formType": "f",
        "submittedAt": "t",
        "body": "b",
        "priority": "normal",
    }


@pytest.mark.parametrize("confidence", [-0.01, 1.01])
def test_confidence_bounds(confidence: float) -> None:
    with pytest.raises(ValidationError):
        Classification(category="other", confidence=confidence, rationale="r")


def test_confidence_serializes_like_json_stringify() -> None:
    assert (
        Classification(category="other", confidence=0, rationale="r").to_wire()["confidence"] == 0
    )
    assert (
        Classification(category="other", confidence=1.0, rationale="r").to_wire()["confidence"] == 1
    )
    assert (
        Classification(category="other", confidence=0.92, rationale="r").to_wire()["confidence"]
        == 0.92
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"category": "question", "confidence": 0.5, "rationale": "r"},
        {"category": "other", "confidence": 0.5},
    ],
)
def test_classification_rejects_bad_input(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Classification.model_validate(bad)


def test_raw_submission_priority_enum() -> None:
    with pytest.raises(ValidationError):
        RawSubmission.model_validate(
            {
                "submissionId": "s",
                "productSlug": "p",
                "formType": "f",
                "submittedAt": "t",
                "body": "b",
                "priority": "urgent",
            }
        )


def test_approval_decision_enum_and_no_decided_at_on_input() -> None:
    ApprovalDecisionInput.model_validate({"decision": "edited", "editedPayload": {"a": 1}})
    with pytest.raises(ValidationError):
        ApprovalDecisionInput.model_validate({"decision": "maybe"})
    with pytest.raises(ValidationError):
        Approval.model_validate({"decision": "approved"})


def test_proposed_action_type_enum() -> None:
    with pytest.raises(ValidationError):
        ProposedAction.model_validate({"type": "send_email", "payload": {}, "reasoning": "r"})


def test_search_limit_bounds_and_default() -> None:
    assert SearchPastSubmissionsInput(contactEmail="a@b.c").limit == 5
    for bad in (0, 21):
        with pytest.raises(ValidationError):
            SearchPastSubmissionsInput(contactEmail="a@b.c", limit=bad)


def test_escalate_message_must_not_be_empty() -> None:
    with pytest.raises(ValidationError):
        EscalateSmsInput(message="", reason="r", idempotencyKey="abc123")


@pytest.mark.parametrize("key", ["", "not-alpha-numeric!", "a" * 65, "has space"])
def test_escalate_idempotency_key_is_alphanumeric_1_to_64(key: str) -> None:
    # Same rule as the Zod regex /^[A-Za-z0-9]{1,64}$/ in escalateSms.ts.
    with pytest.raises(ValidationError):
        EscalateSmsInput(message="m", reason="r", idempotencyKey=key)
    assert EscalateSmsInput(message="m", reason="r", idempotencyKey="A1" * 32).idempotencyKey


def test_draft_reply_tone_default_and_enum() -> None:
    data = DraftReplyInput(submissionBody="b", productSlug="p", category="other", context="")
    assert data.tone == "friendly"
    with pytest.raises(ValidationError):
        DraftReplyInput.model_validate(
            {
                "submissionBody": "b",
                "productSlug": "p",
                "category": "other",
                "context": "",
                "tone": "angry",
            }
        )


@pytest.mark.parametrize(
    ("schema", "title"),
    [
        (ClassifySubmissionOutput, "classify_submission"),
        (ProposeActionOutput, "propose_action"),
        (DraftReplyOutput, "draft_reply"),
    ],
)
def test_structured_output_function_names_match_typescript(
    schema: type[BaseModel], title: str
) -> None:
    assert schema.model_json_schema()["title"] == title


def test_llm_facing_schemas_have_no_description_where_zod_has_none() -> None:
    assert "description" not in ClassifySubmissionOutput.model_json_schema()
    assert "description" not in ProposeActionOutput.model_json_schema()
    props = DraftReplyOutput.model_json_schema()["properties"]
    assert props["draft"]["description"] == "The drafted reply, ready for operator review."
