"""``escalate_sms`` tool.

Port of ``agent/tools/escalateSms.ts``. Texts the operator about a
submission that needs attention now. The ``execute`` node uses it for an
approved ``escalate_sms`` action.

Sending a text is a side effect, so the same two gates as ``tag_and_file``
apply: the human approval interrupt, then ``TRIAGE_EXECUTE``. With the flag
off, an approved escalation is logged, not sent, and ``send_sms`` is never
called. That dry run reports ``status: "dry_run"`` and ``success: false``,
the same as the SMS layer's own dry run: a text that was not sent is never a
success (W5).

``idempotencyKey`` (W4) goes to the provider as ``X-Request-Id``, so a retried
approval cannot text twice.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from triage_agent import sms
from triage_agent.env import execute_enabled
from triage_agent.sms import SmsStatus

logger = logging.getLogger("triage")


class EscalateSmsInput(BaseModel):
    message: str = Field(min_length=1, description="The SMS body to send to the operator.")
    reason: str = Field(description="Why this submission is being escalated (for the audit trail).")
    idempotencyKey: str = Field(
        pattern=r"^[A-Za-z0-9]{1,64}$",
        description=(
            "Per run and action (agent/idempotency.ts). Sent to the SMS provider as "
            "X-Request-Id so a retried approval cannot text twice."
        ),
    )


# Detail written when the TRIAGE_EXECUTE gate stopped the send.
EXECUTE_GATE_DETAIL = "triage-execute-off"


class EscalateSmsResult(BaseModel):
    # True only when the provider returned a message id for a new send.
    success: bool
    status: SmsStatus
    messageId: str | None = None
    # Error code or reason when not sent.
    detail: str | None = None
    # True when TRIAGE_EXECUTE was not "true" and the send was skipped.
    dryRun: bool


def run_escalate_sms(data: EscalateSmsInput) -> EscalateSmsResult:
    """The tool implementation, typed, for direct calls and tests."""
    if not execute_enabled():
        logger.warning(
            "[escalate_sms:dry-run] %s", {"message": data.message, "reason": data.reason}
        )
        return EscalateSmsResult(
            success=False, status="dry_run", detail=EXECUTE_GATE_DETAIL, dryRun=True
        )

    result = sms.send_sms(text=data.message, request_id=data.idempotencyKey)
    return EscalateSmsResult(
        success=result.ok,
        status=result.status,
        messageId=result.message_id,
        detail=result.detail,
        dryRun=False,
    )


def _tool_func(**kwargs: Any) -> dict[str, Any]:
    return run_escalate_sms(EscalateSmsInput(**kwargs)).model_dump(exclude_none=True)


escalate_sms = StructuredTool.from_function(
    func=_tool_func,
    name="escalate_sms",
    description=(
        "Send an SMS alert to the operator about an urgent submission. Returns "
        "{ success, status, messageId?, detail? }. Side-effecting — execute-node use only."
    ),
    args_schema=EscalateSmsInput,
)
