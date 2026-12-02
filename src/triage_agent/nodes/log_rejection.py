"""``log_rejection`` node: the terminal node for a rejected proposal.

Port of ``agent/nodes/logRejection.ts``. Reached when the operator rejects
the proposal. The agent runs nothing; a human handles the submission. This
node only records that the run closed as a rejection.
"""

from __future__ import annotations

from triage_agent._compat import now_iso
from triage_agent.schemas import Execution
from triage_agent.state import TriageState, TriageStateUpdate


def log_rejection(state: TriageState) -> TriageStateUpdate:
    # "success" means the rejection was recorded cleanly; the
    # `approval.decision == "rejected"` field is what marks it a rejection.
    return {"execution": Execution(executed_at=now_iso(), result="success")}
