"""``human_approval`` node, the human-in-the-loop gate.

Port of ``agent/nodes/humanApproval.ts``. Calls ``interrupt()`` to pause the
graph and show the proposal for operator review. The checkpointer saves the
paused state, so the pause survives across processes and restarts. When the
graph resumes with ``Command(resume=...)``, ``interrupt()`` returns that
value and the node finishes.

Important: a node that calls ``interrupt()`` re-runs from its first line on
resume. So this node does nothing but call ``interrupt()`` and shape the
result. No database writes and no other non-repeatable work before it.

The interrupt payload uses the TypeScript field names (``proposedAction``,
``customerTenure``, and so on), so a client reading it sees the same JSON
the TypeScript agent produces.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from triage_agent._compat import now_iso
from triage_agent.schemas import Approval, ApprovalDecisionInput
from triage_agent.state import TriageState, TriageStateUpdate


def approval_request(state: TriageState) -> dict[str, Any]:
    """The JSON the operator reviews. Absent fields stay absent, as in TypeScript."""
    request: dict[str, Any] = {"kind": "approval_request"}
    classification = state.get("classification")
    enrichment = state.get("enrichment")
    proposed = state.get("proposed_action")
    if classification is not None:
        request["classification"] = classification.to_wire()
    if enrichment is not None:
        request["enrichment"] = enrichment.to_wire()
    if proposed is not None:
        request["proposedAction"] = proposed.to_wire()
    return request


def human_approval(state: TriageState) -> TriageStateUpdate:
    # First run: interrupt() raises, and the graph pauses here.
    # Resumed run: interrupt() returns the value from Command(resume=...).
    resume_value = interrupt(approval_request(state))

    decision = ApprovalDecisionInput.model_validate(resume_value)

    return {
        "approval": Approval(
            decision=decision.decision,
            edited_payload=decision.edited_payload,
            operator_note=decision.operator_note,
            decided_at=now_iso(),
        )
    }
