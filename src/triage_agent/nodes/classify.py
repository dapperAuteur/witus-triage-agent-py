"""``classify`` node, the first node in the graph.

Port of ``agent/nodes/classify.ts``. Gives the submission a category, a
confidence, and a short rationale through one structured-output LLM call.
Pure: it reads ``raw_submission`` and returns only ``classification``.

Fail-soft: any error (API down, malformed output, no key) becomes an
``other`` classification with confidence 0, so the graph never crashes on a
bad input.
"""

from __future__ import annotations

from pydantic import ConfigDict

from triage_agent import with_fallback
from triage_agent.fail_soft import CLASSIFY_FAILSOFT_PREFIX as CLASSIFY_FAILSOFT_PREFIX
from triage_agent.schemas import Classification, RawSubmission
from triage_agent.state import TriageState, TriageStateUpdate
from triage_agent.structured import invoke_structured

# CLASSIFY_FAILSOFT_PREFIX now lives in `fail_soft` (its single source of
# truth). It stays importable from here, as the TypeScript classify.ts
# re-exports it from `../fail-soft`, so older imports keep working.


class ClassifySubmissionOutput(Classification):
    # Title = the structured-output function name used by the TypeScript agent.
    model_config = ConfigDict(title="classify_submission")


SYSTEM_PROMPT = """You are the triage classifier for WitUS Inbox, which collects \
form submissions from across the WitUS product ecosystem (CentenarianOS, Work.WitUS, \
FlashLearnAI, Wanderlearn, Fly.WitUS, witus.online, and others).

Classify each submission into exactly one category:

- support_question — the sender wants help understanding or using the product; nothing
  is broken. "How do I…", "Where is…".
- bug_report — the sender describes the product behaving incorrectly: errors, crashes,
  features not working as designed.
- feature_request — the sender suggests new functionality or an improvement.
- billing_issue — anything about payments, charges, refunds, subscriptions, promo codes,
  or pricing.
- abuse — hostile, threatening, harassing, or otherwise abusive content directed at the
  team. Not the same as a frustrated-but-legitimate complaint.
- spam — unsolicited bulk content, scams, phishing, or marketing unrelated to WitUS.
- other — a genuine message that fits none of the above (e.g. plain praise, a general
  comment, an off-topic but harmless note).

Pick the single best-fitting category. Set "confidence" to your true certainty (0–1).
Keep "rationale" to one or two sentences naming the signal that decided the category."""


def build_user_message(raw: RawSubmission) -> str:
    return "\n".join(
        [
            f"Product: {raw.product_slug}",
            f"Form type: {raw.form_type}",
            f"Priority flag: {raw.priority}",
            "",
            "Submission text:",
            raw.body,
        ]
    )


def classify(state: TriageState) -> TriageStateUpdate:
    raw = state["raw_submission"]
    try:
        model = with_fallback.build_structured_model_with_fallback(
            "classify", ClassifySubmissionOutput, temperature=0
        )
        classification = invoke_structured(
            model,
            Classification,
            [("system", SYSTEM_PROMPT), ("human", build_user_message(raw))],
        )
        return {"classification": classification}
    except Exception as err:
        return {
            "classification": Classification(
                category="other",
                confidence=0,
                rationale=f"{CLASSIFY_FAILSOFT_PREFIX} {err}",
            )
        }
