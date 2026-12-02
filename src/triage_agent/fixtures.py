"""Fixture loader and submission adapters.

``tests/fixtures/submissions.json`` is a byte-identical copy of the fixture
file in the TypeScript agent and in the SDK port (25 hand-labeled WitUS Inbox
submissions). Keeping it identical is what makes the parity run fair.

``flatten_payload_to_body`` is a port of ``flattenPayloadToBody`` in the
TypeScript app's ``lib/triage-runner.ts``: the function that turns an Inbox
payload into the ``body`` text the agent reads in production. (The SDK port
uses a slightly different version that adds a "Subject:" label. This port
follows the production LangGraph app.)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from triage_agent._compat import js_json_stringify, now_iso
from triage_agent.schemas import RawSubmission

FIXTURES_PATH = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "submissions.json"


class Fixture(BaseModel):
    id: str
    source: str
    formType: str
    submitterEmail: str | None = None
    submitterName: str | None = None
    priority: Literal["normal", "high"]
    payload: dict[str, Any]
    expectedCategory: str


class FixtureFile(BaseModel):
    submissions: list[Fixture]


def load_fixtures(path: Path = FIXTURES_PATH) -> list[Fixture]:
    return FixtureFile.model_validate(json.loads(path.read_text(encoding="utf-8"))).submissions


def find_fixture(fixture_id: str, path: Path = FIXTURES_PATH) -> Fixture:
    for fixture in load_fixtures(path):
        if fixture.id == fixture_id:
            return fixture
    raise KeyError(f"No fixture with id {fixture_id!r} in {path}")


def flatten_payload_to_body(payload: dict[str, Any]) -> str:
    """Flatten an Inbox payload into one human-readable body string."""
    subject = payload.get("subject") if isinstance(payload.get("subject"), str) else ""
    message = payload.get("message") if isinstance(payload.get("message"), str) else ""
    combined = "\n\n".join(s for s in (subject, message) if s)
    if combined:
        return combined
    # Fall back to the whole payload minus internal markers.
    visible = {k: v for k, v in payload.items() if not k.startswith("_")}
    return js_json_stringify(visible)


def fixture_to_raw_submission(fixture: Fixture, submitted_at: str | None = None) -> RawSubmission:
    return RawSubmission(
        submission_id=fixture.id,
        product_slug=fixture.source,
        form_type=fixture.formType,
        submitted_at=submitted_at or now_iso(),
        body=flatten_payload_to_body(fixture.payload),
        contact_email=fixture.submitterEmail,
        contact_name=fixture.submitterName,
        priority=fixture.priority,
    )


def raw_submission_from_json(data: dict[str, Any]) -> RawSubmission:
    """Accept either a fixture-shaped object (has ``payload``) or a RawSubmission."""
    if "payload" in data and "source" in data:
        return fixture_to_raw_submission(
            Fixture.model_validate({"expectedCategory": "", **data, "id": data.get("id", "file")})
        )
    return RawSubmission.model_validate(data)
