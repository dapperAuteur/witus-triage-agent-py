"""Pydantic models for the triage agent's state payloads.

Port of ``agent/schemas.ts`` (Zod) in the TypeScript agent. Every model here
mirrors one Zod schema: same fields, same enums, same bounds.

Naming: Python attributes are snake_case (``submission_id``). Each model has a
camelCase alias (``submissionId``) and serializes by alias, so the JSON this
package reads and writes uses exactly the TypeScript field names. Both
spellings are accepted on input.

This module imports only pydantic. No LangGraph, no database.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_serializer
from pydantic.alias_generators import to_camel


class WireModel(BaseModel):
    """Base for every state payload: snake_case in Python, camelCase on the wire."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        validate_by_name=True,
        validate_by_alias=True,
        serialize_by_alias=True,
    )

    def to_wire(self) -> dict[str, Any]:
        """JSON-ready dict with the TypeScript field names and no unset optionals.

        Zod's ``.optional()`` means the key is absent, so ``None`` values are
        dropped here to match.
        """
        return self.model_dump(mode="json", by_alias=True, exclude_none=True)


# --------------------------------------------------------------------------
# Raw submission: adapted from the WitUS Inbox `submission` row.
# --------------------------------------------------------------------------

Priority = Literal["normal", "high"]


class RawSubmission(WireModel):
    # WitUS Inbox `submission.id`.
    submission_id: str
    # Inbox `submission.source`, e.g. "witus-online", "flashlearnai".
    product_slug: str
    # Inbox `submission.form_type`, e.g. "contact-form", "bvc-feedback".
    form_type: str
    # ISO timestamp, Inbox `submission.received_at`.
    submitted_at: str
    # Flattened human-readable text derived from `submission.payload`.
    body: str
    contact_email: str | None = None
    contact_name: str | None = None
    priority: Priority


# --------------------------------------------------------------------------
# Classification: output of the `classify` node (LLM, structured).
# --------------------------------------------------------------------------

TRIAGE_CATEGORIES: tuple[str, ...] = (
    "support_question",
    "bug_report",
    "feature_request",
    "billing_issue",
    "abuse",
    "spam",
    "other",
)

TriageCategory = Literal[
    "support_question",
    "bug_report",
    "feature_request",
    "billing_issue",
    "abuse",
    "spam",
    "other",
]

# The only categories that may text the operator (`escalate_sms`). A text is
# the one action that reaches a phone, so the model does not get to choose it
# for anything else, however the submission is worded: any other category's
# `escalate_sms` proposal becomes a draft for a person (nodes/propose.py), and
# `execute` refuses one that slips through. Guardrail gap W3 in the
# TypeScript agent's task 21.
SMS_ESCALATION_CATEGORIES: tuple[TriageCategory, ...] = ("billing_issue", "abuse")


def sms_escalation_allowed(category: str | None) -> bool:
    """True when ``category`` may use ``escalate_sms``."""
    return category in SMS_ESCALATION_CATEGORIES


# No class docstrings on models that are sent to an LLM as a structured-output
# schema: pydantic turns a docstring into the schema's "description", and the
# Zod schemas in the TypeScript agent carry none. Comments keep the prompt the
# model sees the same.
class Classification(WireModel):
    category: TriageCategory
    # Model's self-reported confidence, 0 to 1.
    confidence: float = Field(ge=0, le=1)
    # One or two sentences explaining the category choice.
    rationale: str

    @field_serializer("confidence")
    def _confidence_like_js(self, value: float) -> float | int:
        # JSON.stringify writes 0 and 1, not 0.0 and 1.0. Match it.
        return int(value) if float(value).is_integer() else value


# --------------------------------------------------------------------------
# Enrichment: output of the `enrich` node (deterministic, tools).
# --------------------------------------------------------------------------


class PastSubmissionSummary(WireModel):
    """One prior submission from the same contact (search_past_submissions output)."""

    id: str
    summary: str
    # ISO timestamp of when the prior submission was received.
    date: str


ProductHealth = Literal["green", "yellow", "red"]


class ProductStatus(WireModel):
    """Full get_product_status output: the health plus a human-readable note."""

    status: ProductHealth
    note: str


CustomerTenure = Literal["new", "returning", "longtime"]


class Enrichment(WireModel):
    past_submissions: list[PastSubmissionSummary]
    product_status: ProductHealth
    customer_tenure: CustomerTenure


# --------------------------------------------------------------------------
# Proposed action: output of the `propose` node (LLM, structured).
# --------------------------------------------------------------------------

ACTION_TYPES: tuple[str, ...] = (
    "auto_reply",
    "draft_for_human",
    "escalate_sms",
    "file_in_kb",
    "mark_spam",
    "no_action",
)

ActionType = Literal[
    "auto_reply",
    "draft_for_human",
    "escalate_sms",
    "file_in_kb",
    "mark_spam",
    "no_action",
]


class ProposedAction(WireModel):
    type: ActionType
    # Action-specific data. Kept permissive; validated by each executor.
    payload: dict[str, Any]
    reasoning: str


# --------------------------------------------------------------------------
# Approval: the operator's decision, supplied via the HITL resume.
# --------------------------------------------------------------------------

Decision = Literal["approved", "rejected", "edited"]


class ApprovalDecisionInput(WireModel):
    """The operator's decision as supplied to resume the graph.

    An Approval without ``decidedAt``: the ``human_approval`` node stamps that
    on resume. This is the value carried by ``Command(resume=...)``.
    """

    decision: Decision
    edited_payload: dict[str, Any] | None = None
    operator_note: str | None = None


class Approval(ApprovalDecisionInput):
    decided_at: str


# --------------------------------------------------------------------------
# Execution: output of the `execute` / `log_rejection` nodes.
# --------------------------------------------------------------------------


SmsDelivery = Literal["sent", "duplicate", "dry_run"]


class Execution(WireModel):
    executed_at: str
    result: Literal["success", "failed"]
    error_message: str | None = None
    # For `escalate_sms` only: what the SMS provider said. `sent` carries the
    # provider's message id; `duplicate` means an earlier attempt with the same
    # idempotency key already sent it; `dry_run` means nothing was sent and the
    # result is `failed`, never `success`.
    delivery: SmsDelivery | None = None
    provider_message_id: str | None = None
    # Per run and action (idempotency.py); sent as X-Request-Id.
    idempotency_key: str | None = None


# Every class that can sit in graph state. The checkpointer's serializer
# allow-lists exactly these (see checkpointer.py).
STATE_MODEL_CLASSES: tuple[type[BaseModel], ...] = (
    RawSubmission,
    Classification,
    PastSubmissionSummary,
    Enrichment,
    ProposedAction,
    Approval,
    Execution,
)
