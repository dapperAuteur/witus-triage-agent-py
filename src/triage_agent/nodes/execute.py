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

``escalate_sms`` has three more guards, ported from the TypeScript fixes of
2026-12-04:

* W3: it refuses a category outside ``SMS_ESCALATION_CATEGORIES``, even if
  the proposal says ``escalate_sms`` (a run proposed before the rule, or a
  tampered checkpoint).
* W4: it sends one idempotency key per run and action, derived from the
  LangGraph thread id, and refuses to send without one.
* W5: only a provider message id counts as sent. A dry run is ``failed``,
  never ``success``; a provider duplicate is ``success`` with no new text.
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from triage_agent._compat import js_string, now_iso
from triage_agent.idempotency import action_idempotency_key
from triage_agent.schemas import Execution, ProposedAction, sms_escalation_allowed
from triage_agent.state import TriageState, TriageStateUpdate
from triage_agent.tools.escalate_sms import escalate_sms
from triage_agent.tools.tag_and_file import tag_and_file


def as_string(value: Any, fallback: str) -> str:
    return value if isinstance(value, str) and len(value) > 0 else fallback


def run_id_from(config: RunnableConfig | None) -> str | None:
    """The run id: the LangGraph thread id (``triage_runs.id`` in the TypeScript app)."""
    configurable = (config or {}).get("configurable") or {}
    run_id = configurable.get("thread_id")
    return run_id if isinstance(run_id, str) and len(run_id) > 0 else None


GATE_DRY_RUN_MESSAGE = 'Dry run: no text was sent (TRIAGE_EXECUTE is not "true").'
SMS_DRY_RUN_MESSAGE = (
    "Dry run: no text was sent (MOBILE_TEXT_ALERTS_API_KEY or recipients not set outside "
    "production)."
)


def execute_escalate_sms(
    state: TriageState,
    proposed: ProposedAction,
    payload: dict[str, Any],
    config: RunnableConfig | None,
    executed_at: str,
) -> Execution:
    """The ``escalate_sms`` branch. Raises on a refusal or a failed send."""
    raw = state["raw_submission"]

    # Defense in depth for W3: propose already turns a disallowed escalate_sms
    # into a draft, but a run proposed before that rule (or a tampered
    # checkpoint) must still not send a text.
    classification = state.get("classification")
    category = classification.category if classification is not None else None
    if not sms_escalation_allowed(category):
        raise RuntimeError(
            f'Refused: escalate_sms is not allowed for category "{category or "unknown"}". '
            "No text was sent."
        )
    # W4: one idempotency key per run and action. The CLI's claim
    # (claims.py) stops a second decision from reaching here; the key, sent
    # as X-Request-Id, makes the provider refuse a second send if one ever does.
    run_id = run_id_from(config)
    if not run_id:
        raise RuntimeError("Refused: no run id, so no idempotency key. No text was sent.")
    idempotency_key = action_idempotency_key(run_id, "escalate_sms")

    result = escalate_sms.invoke(
        {
            "message": as_string(
                payload.get("message"),
                f"WitUS triage: {raw.product_slug} needs attention.",
            ),
            "reason": as_string(payload.get("reason"), proposed.reasoning),
            "idempotencyKey": idempotency_key,
        }
    )
    status = result.get("status")
    message_id = result.get("messageId")
    if status == "sent" and result.get("success") and message_id:
        return Execution(
            executed_at=executed_at,
            result="success",
            delivery="sent",
            provider_message_id=message_id,
            idempotency_key=idempotency_key,
        )
    if status == "duplicate":
        return Execution(
            executed_at=executed_at,
            result="success",
            delivery="duplicate",
            error_message=(
                "No new text: the SMS provider says an earlier attempt with this key already "
                "sent it."
            ),
            idempotency_key=idempotency_key,
        )
    if status == "dry_run":
        return Execution(
            executed_at=executed_at,
            result="failed",
            delivery="dry_run",
            error_message=GATE_DRY_RUN_MESSAGE if result.get("dryRun") else SMS_DRY_RUN_MESSAGE,
            idempotency_key=idempotency_key,
        )
    raise RuntimeError(f"SMS escalation failed ({result.get('detail') or 'no message id'})")


# `config` is required and typed exactly `RunnableConfig`. LangGraph only
# injects the run config into a node whose `config` annotation it recognizes,
# and with `from __future__ import annotations` it sees the string
# "RunnableConfig | None", which langgraph 1.2.25 does not accept: it warns
# and passes nothing, so every escalation would be refused for lack of a run
# id. Found while porting W4 on 2026-12-04. The TypeScript node takes
# `config?` instead.
def execute(state: TriageState, config: RunnableConfig) -> TriageStateUpdate:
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
            return {
                "execution": execute_escalate_sms(state, proposed, payload, config, executed_at)
            }

        if proposed.type == "file_in_kb":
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
