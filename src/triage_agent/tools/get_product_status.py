"""``get_product_status`` tool.

Port of ``agent/tools/getProductStatus.ts``. Reports a traffic-light health
signal for a WitUS product, from how many submissions for that product were
classified ``bug_report`` in the last 7 days:

    red    3 or more recent bug reports
    yellow 1 or 2
    green  none

Read-only: one SELECT joining ``triage_runs`` and ``submission``, run in a
READ ONLY transaction. The SQL is the statement Drizzle builds in the
TypeScript tool.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from triage_agent.db import read_only_connection
from triage_agent.schemas import ProductStatus

RECENT_WINDOW_DAYS = 7

QUERY = (
    "SELECT count(*) AS bug_count "
    "FROM triage_runs "
    "INNER JOIN submission ON triage_runs.submission_id = submission.id "
    "WHERE submission.source = %s "
    "AND triage_runs.created_at >= %s "
    "AND triage_runs.classification ->> 'category' = 'bug_report'"
)


class GetProductStatusInput(BaseModel):
    productSlug: str = Field(description="The product slug, e.g. 'flashlearnai' or 'fly-witus'.")


def status_from_count(product_slug: str, bug_count: int) -> ProductStatus:
    """Map a bug count to the traffic light. Pure, so tests can cover it offline."""
    window = RECENT_WINDOW_DAYS
    if bug_count >= 3:
        return ProductStatus(
            status="red",
            note=f"{bug_count} bug reports triaged for {product_slug} in the last {window} days.",
        )
    if bug_count >= 1:
        return ProductStatus(
            status="yellow",
            note=(
                f"{bug_count} bug report(s) triaged for {product_slug} in the last {window} days."
            ),
        )
    return ProductStatus(
        status="green",
        note=f"No bug reports triaged for {product_slug} in the last {window} days.",
    )


def run_get_product_status(data: GetProductStatusInput) -> ProductStatus:
    """The tool implementation, typed, for direct calls and tests."""
    since = datetime.now(UTC) - timedelta(days=RECENT_WINDOW_DAYS)
    with read_only_connection() as conn:
        row = conn.execute(QUERY, (data.productSlug, since)).fetchone()
    bug_count = int(row["bug_count"]) if row else 0
    return status_from_count(data.productSlug, bug_count)


def _tool_func(**kwargs: Any) -> dict[str, Any]:
    return run_get_product_status(GetProductStatusInput(**kwargs)).to_wire()


get_product_status = StructuredTool.from_function(
    func=_tool_func,
    name="get_product_status",
    description=(
        "Get the current health (green / yellow / red) of a WitUS product, based "
        "on the volume of recently triaged bug reports. Returns { status, note }."
    ),
    args_schema=GetProductStatusInput,
)
