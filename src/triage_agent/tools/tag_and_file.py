"""``tag_and_file`` tool.

Port of ``agent/tools/tagAndFile.ts``. Files a submission away: records
triage tags and a folder on the submission's payload and closes it. The
``execute`` node uses it for approved ``file_in_kb`` and ``mark_spam``
actions.

This tool writes to the ``submission`` table, so two gates stand in front of
the write:

1. Human approval. The graph only reaches ``execute`` after the operator
   approves at the ``human_approval`` interrupt.
2. ``TRIAGE_EXECUTE``. Even an approved call is a dry run unless the env
   var is exactly ``true``. This gate comes from the SDK port and is not in
   the TypeScript agent, which owns its database outright.

The dry-run check runs first and touches nothing, not even a connection. The
write itself is the statement Drizzle builds in the TypeScript tool:

    UPDATE submission
    SET status = 'closed', payload = payload || $1::jsonb
    WHERE id = $2
    RETURNING id
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from triage_agent._compat import js_json_stringify, now_iso
from triage_agent.db import write_connection
from triage_agent.env import execute_enabled
from triage_agent.tools.search_past_submissions import UUID_RE

logger = logging.getLogger("triage")

UPDATE_SQL = (
    "UPDATE submission SET status = 'closed', payload = payload || %s::jsonb "
    "WHERE id = %s RETURNING id"
)


class TagAndFileInput(BaseModel):
    submissionId: str = Field(description="The submission to tag and file.")
    tags: list[str] = Field(description="Triage tags to record on the submission.")
    folder: str = Field(description="The folder / category the submission is filed under.")


class TagAndFileResult(BaseModel):
    success: bool
    # True when TRIAGE_EXECUTE was not "true" and the write was skipped.
    dryRun: bool


def run_tag_and_file(data: TagAndFileInput) -> TagAndFileResult:
    """The tool implementation, typed, for direct calls and tests."""
    if not execute_enabled():
        logger.warning(
            "[tag_and_file:dry-run] %s",
            {"submissionId": data.submissionId, "tags": data.tags, "folder": data.folder},
        )
        return TagAndFileResult(success=True, dryRun=True)

    # `submission.id` is a uuid column; a non-uuid id would error in Postgres
    # and cannot match a row anyway.
    if not UUID_RE.match(data.submissionId):
        return TagAndFileResult(success=False, dryRun=False)

    patch = js_json_stringify(
        {"_triage": {"tags": data.tags, "folder": data.folder, "filedAt": now_iso()}}
    )
    with write_connection() as conn:
        updated = conn.execute(UPDATE_SQL, (patch, data.submissionId)).fetchall()
    return TagAndFileResult(success=len(updated) > 0, dryRun=False)


def _tool_func(**kwargs: Any) -> dict[str, Any]:
    return run_tag_and_file(TagAndFileInput(**kwargs)).model_dump()


tag_and_file = StructuredTool.from_function(
    func=_tool_func,
    name="tag_and_file",
    description=(
        "File a submission: record triage tags + a folder on it and close it. "
        "Returns { success }. Side-effecting — execute-node use only."
    ),
    args_schema=TagAndFileInput,
)
