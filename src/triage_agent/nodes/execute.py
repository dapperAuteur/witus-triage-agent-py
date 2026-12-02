"""``execute`` node: runs the approved action.

Port of ``agent/nodes/execute.ts``. Reached only after ``human_approval``
records an ``approved`` or ``edited`` decision, so nothing here runs without
operator approval. When the operator edited the proposal,
``approval.edited_payload`` wins over the original payload.

Every branch is wrapped, so a failure becomes ``execution.result ==
"failed"`` with a message instead of crashing the graph.

The two mutating tools (``escalate_sms``, ``tag_and_file``) are also behind
the ``TRIAGE_EXECUTE`` gate inside each tool: without it, an approved action
is a logged dry run.
"""

from __future__ import annotations

from typing import Any

from triage_agent._compat import js_string, now_iso
from triage_agent.schemas import Execution
from triage_agent.state import TriageState, TriageStateUpdate
from triage_agent.tools.escalate_sms import escalate_sms
from triage_agent.tools.tag_and_file import tag_and_file


def as_string(value: Any, fallback: str) -> str:
    return value if isinstance(value, str) and len(value) > 0 else fallback


def execute(state: TriageState) -> TriageStateUpdate:
    executed_at = now_iso()
    proposed = state.get("proposed_action")
    approval = state.get("approval")
    raw = state["raw_submission"]

    if not proposed:
        return {
            "execution": Execution(
                executed_at=executed_at,
                result="failed",
                error_message="No proposed action to execute.",
            )
        }

    # Operator edits win over the original proposal payload. The check is
    # `is not None` on purpose: in JavaScript an empty object is truthy, so an
    # edited payload of {} still replaces the original there too.
    payload: dict[str, Any] = (
        approval.edited_payload
        if approval is not None
        and approval.decision == "edited"
        and approval.edited_payload is not None
        else proposed.payload
    )

    try:
        if proposed.type == "escalate_sms":
            result = escalate_sms.invoke(
                {
                    "message": as_string(
                        payload.get("message"),
                        f"WitUS triage: {raw.product_slug} needs attention.",
                    ),
                    "reason": as_string(payload.get("reason"), proposed.reasoning),
                }
            )
            if not result["success"]:
                message_id = result.get("messageId")
                shown = message_id if message_id is not None else "undefined"
                raise RuntimeError(f"SMS escalation failed ({shown})")

        elif proposed.type == "file_in_kb":
            tags_value = payload.get("suggestedTags")
            result = tag_and_file.invoke(
                {
                    "submissionId": raw.submission_id,
                    "tags": [js_string(t) for t in tags_value]
                    if isinstance(tags_value, list)
                    else [],
                    "folder": as_string(payload.get("folder"), "uncategorized"),
                }
            )
            if not result["success"]:
                raise RuntimeError("Could not file the submission (not found).")

        elif proposed.type == "mark_spam":
            result = tag_and_file.invoke(
                {"submissionId": raw.submission_id, "tags": ["spam"], "folder": "spam"}
            )
            if not result["success"]:
                raise RuntimeError("Could not file the submission as spam (not found).")

        # auto_reply and draft_for_human: v1 keeps the drafted reply on the
        # proposal for the operator (and WitUS Inbox) to send. No reply-send
        # integration here. no_action: nothing to do.

        return {"execution": Execution(executed_at=executed_at, result="success")}
    except Exception as err:
        return {
            "execution": Execution(executed_at=executed_at, result="failed", error_message=str(err))
        }
