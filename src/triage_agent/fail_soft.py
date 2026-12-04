"""Fail-soft markers and the check that reads them.

Port of ``agent/fail-soft.ts``. classify, propose, and draft_reply never
raise: on any error they return a safe default (an ``other`` classification
with confidence 0, a ``no_action`` proposal, a "write this manually" draft),
so the graph still reaches the operator. That keeps the queue moving, but a
run that failed soft is not a healthy run: the operator is looking at a
default, not the agent's work. ``failed_soft_nodes`` lets the caller tell
the two apart. The TypeScript runner uses it to skip the heartbeat and write
a ``degraded`` audit row; this port's CLI prints it (guardrail gap W2).

Pure, with no imports from the rest of the package.
"""

from __future__ import annotations

from typing import Any, Literal

# Prefix the classify fail-soft path writes into `rationale`. The parity script
# matches on it to tell an infrastructure failure from a real classification.
# No trailing space; the f-string adds the space before the error message.
CLASSIFY_FAILSOFT_PREFIX = 'Classification failed; defaulted to "other".'

# Prefix the propose fail-soft path writes into `reasoning`.
PROPOSE_FAILSOFT_PREFIX = "Proposal failed; defaulted to no_action."

# Prefix the draft_reply fail-soft path writes into its one citation.
DRAFT_FAILSOFT_CITATION_PREFIX = "draft_reply error:"

FailSoftNode = Literal["classify", "propose", "draft_reply"]


def failed_soft_nodes(
    classification: Any = None, proposed_action: Any = None
) -> list[FailSoftNode]:
    """Which LLM nodes fell back to their fail-soft default in this run.

    Takes the ``classification`` and ``proposed_action`` state values (or
    ``None`` when the run has not reached them).
    """
    nodes: list[FailSoftNode] = []
    rationale = getattr(classification, "rationale", None)
    if isinstance(rationale, str) and rationale.startswith(CLASSIFY_FAILSOFT_PREFIX):
        nodes.append("classify")
    reasoning = getattr(proposed_action, "reasoning", None)
    if isinstance(reasoning, str) and reasoning.startswith(PROPOSE_FAILSOFT_PREFIX):
        nodes.append("propose")
    payload = getattr(proposed_action, "payload", None)
    citations = payload.get("citations") if isinstance(payload, dict) else None
    if isinstance(citations, list) and any(
        isinstance(c, str) and c.startswith(DRAFT_FAILSOFT_CITATION_PREFIX) for c in citations
    ):
        nodes.append("draft_reply")
    return nodes
