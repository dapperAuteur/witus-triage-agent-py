"""``draft_reply`` tool.

Port of ``agent/tools/draftReply.ts``. Drafts a customer-facing reply to a
WitUS Inbox submission. The ``propose`` node uses it when the recommended
action is ``auto_reply`` or ``draft_for_human``. One small structured-output
LLM call.

Fail-soft: if the LLM call errors, it returns a placeholder draft instead of
raising, so ``propose`` always has a payload to attach.
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from triage_agent import with_fallback
from triage_agent.fail_soft import DRAFT_FAILSOFT_CITATION_PREFIX
from triage_agent.schemas import TriageCategory
from triage_agent.structured import invoke_structured

Tone = Literal["friendly", "professional", "apologetic", "concise"]


# Tool input field names are camelCase on purpose: they are the argument
# names a model would see if the tool were bound, and they match the Zod
# schema in the TypeScript agent exactly.
class DraftReplyInput(BaseModel):
    submissionBody: str = Field(description="The original submission text to reply to.")
    productSlug: str = Field(
        description="The product the submission is about, e.g. 'flashlearnai'."
    )
    category: TriageCategory = Field(description="The submission's triage classification.")
    context: str = Field(
        description="Background the reply may draw on — customer history, product status."
    )
    tone: Tone = Field(default="friendly", description="The tone the reply should take.")


class DraftReplyOutput(BaseModel):
    # Title = the structured-output function name used by the TypeScript agent.
    model_config = ConfigDict(title="draft_reply")

    draft: str = Field(description="The drafted reply, ready for operator review.")
    citations: list[str] = Field(
        description="Short notes on any background context the draft relied on (may be empty)."
    )


SYSTEM_PROMPT = """You draft replies to customer submissions for the WitUS product \
ecosystem. Write a reply the operator can review and send.

Rules:
- Match the requested tone.
- Be concise, specific, and genuinely helpful — no filler, no over-apologizing.
- Never invent facts, features, timelines, refunds, or policies. If something needs a
  human decision or information you do not have, say the team will follow up rather than
  guessing.
- Do not promise anything the operator has not approved.
- Sign off as "The WitUS team".

Return the drafted reply and, in "citations", short notes on any background context you
used (e.g. "referenced the customer's earlier streak question"). Leave citations empty if
the draft used none."""

FAILSOFT_DRAFT = "(Automated draft generation failed. Please write this reply manually.)"


def build_user_message(data: DraftReplyInput) -> str:
    return "\n".join(
        [
            f"Product: {data.productSlug}",
            f"Category: {data.category}",
            f"Requested tone: {data.tone}",
            f"Background context: {data.context or '(none)'}",
            "",
            "Submission to reply to:",
            data.submissionBody,
        ]
    )


def run_draft_reply(data: DraftReplyInput) -> DraftReplyOutput:
    """The tool implementation, typed, for direct calls and tests."""
    try:
        model = with_fallback.build_structured_model_with_fallback(
            "draft_reply", DraftReplyOutput, temperature=0.3
        )
        return invoke_structured(
            model,
            DraftReplyOutput,
            [("system", SYSTEM_PROMPT), ("human", build_user_message(data))],
        )
    except Exception as err:
        return DraftReplyOutput(
            draft=FAILSOFT_DRAFT,
            citations=[f"{DRAFT_FAILSOFT_CITATION_PREFIX} {err}"],
        )


def _tool_func(**kwargs: Any) -> dict[str, Any]:
    return run_draft_reply(DraftReplyInput(**kwargs)).model_dump()


draft_reply = StructuredTool.from_function(
    func=_tool_func,
    name="draft_reply",
    description=(
        "Draft a customer-facing reply to a WitUS Inbox submission. Returns "
        "{ draft, citations }. Use it for auto_reply and draft_for_human actions."
    ),
    args_schema=DraftReplyInput,
)
