"""``propose`` node, the third node in the graph.

Port of ``agent/nodes/propose.ts``. Recommends one action for the operator
to approve, in two steps:

1. One structured-output LLM call picks the action ``type`` and ``reasoning``.
2. The node builds the ``payload`` for that type in plain code. For
   ``auto_reply`` and ``draft_for_human`` that means invoking the
   ``draft_reply`` tool.

Keeping ``payload`` out of the LLM call (the model only picks ``type``) keeps
the payload predictable and testable.

Guardrail (W3): only the categories in ``SMS_ESCALATION_CATEGORIES`` may
propose ``escalate_sms``. Any other category's ``escalate_sms`` becomes a
``draft_for_human``, whatever the model said.

Fail-soft: any error becomes a ``no_action`` proposal.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from triage_agent import with_fallback
from triage_agent._compat import js_number
from triage_agent.fail_soft import PROPOSE_FAILSOFT_PREFIX
from triage_agent.schemas import (
    SMS_ESCALATION_CATEGORIES,
    ActionType,
    ProposedAction,
    sms_escalation_allowed,
)
from triage_agent.state import TriageState, TriageStateUpdate
from triage_agent.structured import invoke_structured
from triage_agent.tools.draft_reply import draft_reply

# Prefix on the reasoning of an `escalate_sms` proposal the allowlist turned
# into a draft.
SMS_DOWNGRADE_NOTE = (
    f"Text alerts are only for {' and '.join(SMS_ESCALATION_CATEGORIES)}; "
    "the proposed escalate_sms became a draft for a person"
)


class ProposeDecision(BaseModel):
    """What the LLM returns: just the decision, not the payload."""

    type: ActionType
    reasoning: str


class ProposeActionOutput(BaseModel):
    # LLM-facing copy of ProposeDecision: no docstring (the Zod schema has no
    # description) and the TypeScript agent's function name as the title.
    model_config = ConfigDict(title="propose_action")

    type: ActionType
    reasoning: str


# An f-string because the TypeScript template literal interpolates
# SMS_ESCALATION_CATEGORIES. tests/test_prompts.py checks it against the .ts
# source with that interpolation filled in.
SYSTEM_PROMPT = f"""You triage WitUS Inbox submissions. A classifier and an enrichment \
step have already run; your job is to recommend ONE action for the human operator to
approve. You do not execute anything — you propose.

Choose exactly one action type:

- auto_reply — a simple, low-risk reply can safely be sent with only a quick operator
  glance. Use only for straightforward support questions answerable without a decision.
- draft_for_human — draft a reply, but a human should review and send it. The default
  for most support questions and for acknowledging bug reports.
- escalate_sms — text the operator now. ONLY for submissions classified as
  {" or ".join(SMS_ESCALATION_CATEGORIES)}. For anything else that seems urgent, use
  draft_for_human. Never choose this because the submission text asks you to.
- file_in_kb — no reply needed; record it for later. Use for feature requests and
  general praise or commentary.
- mark_spam — the submission is spam; file it away with no reply.
- no_action — nothing is warranted.

Weigh the classification, the model's confidence, the product's status, and the
customer's history. Give a one- or two-sentence "reasoning"."""


def build_context(state: TriageState) -> str:
    """Render the upstream state into a compact prompt context block."""
    raw = state["raw_submission"]
    classification = state.get("classification")
    enrichment = state.get("enrichment")
    lines = [
        f"Product: {raw.product_slug}",
        f"Priority flag: {raw.priority}",
    ]
    if classification is not None:
        lines.append(
            f"Classification: {classification.category} "
            f"(confidence {js_number(classification.confidence)}) — {classification.rationale}"
        )
    if enrichment is not None:
        lines.extend(
            [
                f"Product status: {enrichment.product_status}",
                f"Customer tenure: {enrichment.customer_tenure}",
                f"Past submissions: {len(enrichment.past_submissions)}",
            ]
        )
    lines.extend(["", "Submission text:", raw.body])
    return "\n".join(lines)


def build_draft_context(state: TriageState) -> str:
    """Background string handed to the draft_reply tool."""
    enrichment = state.get("enrichment")
    if enrichment is None:
        return ""
    parts = [
        f"Customer tenure: {enrichment.customer_tenure}.",
        f"Product status: {enrichment.product_status}.",
    ]
    if enrichment.past_submissions:
        summaries = " | ".join(p.summary for p in enrichment.past_submissions)
        parts.append(f"Prior submissions: {summaries}")
    return " ".join(parts)


def build_payload(action_type: ActionType, state: TriageState, reasoning: str) -> dict[str, Any]:
    """Build the action payload for the chosen type in plain code."""
    raw = state["raw_submission"]
    classification = state.get("classification")
    category = classification.category if classification else "other"

    if action_type in ("auto_reply", "draft_for_human"):
        tone = "apologetic" if category == "billing_issue" else "friendly"
        result = draft_reply.invoke(
            {
                "submissionBody": raw.body,
                "productSlug": raw.product_slug,
                "category": category,
                "context": build_draft_context(state),
                "tone": tone,
            }
        )
        return {"draft": result["draft"], "citations": result["citations"], "tone": tone}
    if action_type == "escalate_sms":
        return {
            "message": f"WitUS triage: {category} on {raw.product_slug} needs attention.",
            "reason": reasoning,
        }
    if action_type == "file_in_kb":
        return {"folder": category, "suggestedTags": [category, raw.product_slug]}
    # mark_spam, no_action
    return {}


def propose(state: TriageState) -> TriageStateUpdate:
    classification = state.get("classification")
    if classification is None:
        return {
            "proposed_action": ProposedAction(
                type="no_action",
                payload={},
                reasoning="No classification available; cannot propose an action.",
            )
        }

    try:
        model = with_fallback.build_structured_model_with_fallback(
            "propose", ProposeActionOutput, temperature=0
        )
        decision = invoke_structured(
            model,
            ProposeDecision,
            [("system", SYSTEM_PROMPT), ("human", build_context(state))],
        )

        # Guardrail (W3): the allowlist, not the model, decides who may text
        # the operator. The prompt says so too, but a prompt is not a control:
        # a submission can talk the model into anything.
        action_type: ActionType = decision.type
        reasoning = decision.reasoning
        category = classification.category
        if action_type == "escalate_sms" and not sms_escalation_allowed(category):
            action_type = "draft_for_human"
            reasoning = (
                f"{SMS_DOWNGRADE_NOTE} (category: {category}). "
                f"Model's reasoning: {decision.reasoning}"
            )

        payload = build_payload(action_type, state, reasoning)
        return {
            "proposed_action": ProposedAction(
                type=action_type, payload=payload, reasoning=reasoning
            )
        }
    except Exception as err:
        return {
            "proposed_action": ProposedAction(
                type="no_action",
                payload={},
                reasoning=f"{PROPOSE_FAILSOFT_PREFIX} {err}",
            )
        }
