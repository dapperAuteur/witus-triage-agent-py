"""``search_past_submissions`` tool.

Port of ``agent/tools/searchPastSubmissions.ts``. Looks up prior WitUS Inbox
submissions from the same contact email, so the agent can tell a first-time
sender from a returning one. Read-only: one SELECT on the ``submission``
table, run in a READ ONLY transaction.

The SQL is the statement Drizzle builds in the TypeScript tool:

    SELECT id, payload, received_at FROM submission
    WHERE submitter_email = $1 [AND id <> $2]
    ORDER BY received_at DESC
    LIMIT $3
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from triage_agent._compat import to_js_iso
from triage_agent.db import read_only_connection
from triage_agent.schemas import PastSubmissionSummary

UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
)


class SearchPastSubmissionsInput(BaseModel):
    contactEmail: str = Field(
        description="The contact's email address to find prior submissions for."
    )
    limit: int = Field(
        default=5, ge=1, le=20, description="Maximum number of prior submissions to return."
    )
    excludeSubmissionId: str | None = Field(
        default=None, description="The current submission's id, excluded from the results."
    )


def summarize_payload(payload: Any) -> str:
    """A short, human-readable summary from a submission's jsonb payload."""
    if isinstance(payload, dict):
        subject = payload.get("subject")
        if isinstance(subject, str) and subject.strip():
            return subject.strip()[:140]
        message = payload.get("message")
        if isinstance(message, str) and message.strip():
            flat = re.sub(r"\s+", " ", message.strip())
            return f"{flat[:137]}..." if len(flat) > 140 else flat
    return "(no readable content)"


def build_query(data: SearchPastSubmissionsInput) -> tuple[str, tuple[Any, ...]]:
    """The SQL and parameters. Split out so tests can check it without a database."""
    # Only apply the exclusion when the id is a real uuid: `submission.id` is a
    # uuid column, and comparing it to a non-uuid string errors in Postgres.
    # A non-uuid id cannot match a real row anyway, so skipping it is correct.
    exclude = data.excludeSubmissionId
    if exclude and UUID_RE.match(exclude):
        return (
            "SELECT id, payload, received_at FROM submission "
            "WHERE submitter_email = %s AND id <> %s "
            "ORDER BY received_at DESC LIMIT %s",
            (data.contactEmail, exclude, data.limit),
        )
    return (
        "SELECT id, payload, received_at FROM submission "
        "WHERE submitter_email = %s "
        "ORDER BY received_at DESC LIMIT %s",
        (data.contactEmail, data.limit),
    )


def run_search_past_submissions(data: SearchPastSubmissionsInput) -> list[PastSubmissionSummary]:
    """The tool implementation, typed, for direct calls and tests."""
    sql, params = build_query(data)
    with read_only_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [
        PastSubmissionSummary(
            id=str(row["id"]),
            summary=summarize_payload(row["payload"]),
            date=to_js_iso(row["received_at"]),
        )
        for row in rows
    ]


def _tool_func(**kwargs: Any) -> list[dict[str, Any]]:
    data = SearchPastSubmissionsInput(**kwargs)
    return [row.to_wire() for row in run_search_past_submissions(data)]


search_past_submissions = StructuredTool.from_function(
    func=_tool_func,
    name="search_past_submissions",
    description=(
        "Find prior WitUS Inbox submissions from the same contact email. Returns "
        "a list of { id, summary, date }, newest first. Use it to judge whether "
        "a sender is new or returning and to see their history."
    ),
    args_schema=SearchPastSubmissionsInput,
)
