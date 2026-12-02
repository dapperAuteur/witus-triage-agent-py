"""Graph state for the triage agent.

Port of ``agent/state.ts``. ``TriageState`` is the one object that flows
through every node. Each node is a function ``(state) -> partial update``: it
reads what it needs and returns only the keys it sets. LangGraph merges the
partial with last-write-wins, the default for a plain TypedDict key (the same
as a plain ``Annotation`` in LangGraph JS).

The optional keys fill in as the graph runs:

    classify                -> classification
    enrich                  -> enrichment
    propose                 -> proposed_action
    human_approval (resume) -> approval
    execute / log_rejection -> execution

Field name mapping (TypeScript -> Python):

    rawSubmission  -> raw_submission
    classification -> classification
    enrichment     -> enrichment
    proposedAction -> proposed_action
    approval       -> approval
    execution      -> execution
"""

from __future__ import annotations

from typing import TypedDict

from triage_agent.schemas import (
    Approval,
    Classification,
    Enrichment,
    Execution,
    ProposedAction,
    RawSubmission,
)


class TriageState(TypedDict, total=False):
    # Set once, at graph invocation. The adapted Inbox submission.
    raw_submission: RawSubmission
    # Set by `classify`.
    classification: Classification | None
    # Set by `enrich`.
    enrichment: Enrichment | None
    # Set by `propose`.
    proposed_action: ProposedAction | None
    # Set by `human_approval` when the graph resumes from the interrupt.
    approval: Approval | None
    # Set by `execute` or `log_rejection`.
    execution: Execution | None


# What a node may return: a partial update merged into state. TypedDict with
# total=False already makes every key optional, so the update type is the
# state type itself.
TriageStateUpdate = TriageState
