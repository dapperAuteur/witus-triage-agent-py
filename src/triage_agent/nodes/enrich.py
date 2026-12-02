"""``enrich`` node, the second node in the graph.

Port of ``agent/nodes/enrich.ts``. Gathers context the operator and the
``propose`` node will want: the contact's prior submissions, the product's
current health, and how long the contact has been around. No LLM call. It
invokes two read-only tools in a fixed order and derives ``customer_tenure``
from the result.

Fail-soft: if the database is unreachable, enrichment degrades to an empty,
neutral result. Best-effort context must never crash the graph.
"""

from __future__ import annotations

import logging

from pydantic import TypeAdapter

from triage_agent.schemas import (
    CustomerTenure,
    Enrichment,
    PastSubmissionSummary,
    ProductStatus,
)
from triage_agent.state import TriageState, TriageStateUpdate
from triage_agent.tools.get_product_status import get_product_status
from triage_agent.tools.search_past_submissions import search_past_submissions

logger = logging.getLogger("triage")

_past_submissions = TypeAdapter(list[PastSubmissionSummary])


def derive_tenure(past_submission_count: int) -> CustomerTenure:
    """Infer customer tenure from how many prior submissions the contact has."""
    if past_submission_count == 0:
        return "new"
    if past_submission_count <= 2:
        return "returning"
    return "longtime"


def neutral_enrichment() -> Enrichment:
    return Enrichment(past_submissions=[], product_status="green", customer_tenure="new")


def enrich(state: TriageState) -> TriageStateUpdate:
    raw = state["raw_submission"]
    try:
        # Tool 1: prior submissions from the same contact (skip if no email).
        past = (
            _past_submissions.validate_python(
                search_past_submissions.invoke(
                    {
                        "contactEmail": raw.contact_email,
                        "limit": 5,
                        "excludeSubmissionId": raw.submission_id,
                    }
                )
            )
            if raw.contact_email
            else []
        )

        # Tool 2: current product health.
        status = ProductStatus.model_validate(
            get_product_status.invoke({"productSlug": raw.product_slug})
        )

        return {
            "enrichment": Enrichment(
                past_submissions=past,
                product_status=status.status,
                customer_tenure=derive_tenure(len(past)),
            )
        }
    except Exception as err:
        logger.error("[enrich] degraded to neutral enrichment: %s", err)
        return {"enrichment": neutral_enrichment()}
