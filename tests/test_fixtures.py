"""The fixture file: byte-identical to the sibling repos, and it parses."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from triage_agent.fixtures import (
    FIXTURES_PATH,
    find_fixture,
    fixture_to_raw_submission,
    flatten_payload_to_body,
    load_fixtures,
    raw_submission_from_json,
)
from triage_agent.schemas import TRIAGE_CATEGORIES

# sha256 of tests/fixtures/submissions.json as copied on 2026-12-01 from
# witus-triage-agent-sdk (also identical to witus-triage-agent's copy).
FIXTURE_SHA256 = "13a849b72d92328474e1a84efbbef9f443e4b303269c4bed0cb5f0625d8e8714"

SIBLINGS = Path(__file__).resolve().parents[2]
SIBLING_COPIES = [
    SIBLINGS / "witus-triage-agent" / "__tests__" / "fixtures" / "submissions.json",
    SIBLINGS / "witus-triage-agent-sdk" / "__tests__" / "fixtures" / "submissions.json",
]


def test_fixture_file_hash_is_pinned() -> None:
    assert hashlib.sha256(FIXTURES_PATH.read_bytes()).hexdigest() == FIXTURE_SHA256


@pytest.mark.parametrize("copy", SIBLING_COPIES, ids=lambda p: p.parts[-4])
def test_fixture_file_matches_sibling_repo(copy: Path) -> None:
    if not copy.exists():
        pytest.skip(f"sibling repo not checked out next to this one: {copy}")
    assert copy.read_bytes() == FIXTURES_PATH.read_bytes()


def test_fixture_file_parses() -> None:
    fixtures = load_fixtures()
    assert len(fixtures) == 25
    assert [f.id for f in fixtures] == [f"fixture-{i:02d}" for i in range(1, 26)]
    for fixture in fixtures:
        assert fixture.expectedCategory in TRIAGE_CATEGORIES
        raw = fixture_to_raw_submission(fixture)
        assert raw.submission_id == fixture.id
        assert raw.product_slug == fixture.source
        assert raw.body


def test_find_fixture_unknown_id() -> None:
    with pytest.raises(KeyError):
        find_fixture("fixture-99")


def test_flatten_joins_subject_and_message_like_triage_runner() -> None:
    assert flatten_payload_to_body({"subject": "S", "message": "M"}) == "S\n\nM"
    assert flatten_payload_to_body({"message": "only message"}) == "only message"
    assert flatten_payload_to_body({"subject": "only subject"}) == "only subject"


def test_flatten_falls_back_to_compact_json_without_internal_keys() -> None:
    body = flatten_payload_to_body({"rating": 5, "_fixture": "x", "note": "héllo"})
    assert body == '{"rating":5,"note":"héllo"}'


def test_fixture_05_body_is_the_message() -> None:
    raw = fixture_to_raw_submission(find_fixture("fixture-05"))
    assert raw.body.startswith("CONGRATULATIONS!!!")
    assert raw.contact_email == "noreply@bulk-mailer.example"


def test_raw_submission_from_json_accepts_both_shapes() -> None:
    fixture_shaped = raw_submission_from_json(
        {
            "source": "fly-witus",
            "formType": "contact-form",
            "priority": "high",
            "payload": {"message": "Save fails"},
        }
    )
    assert fixture_shaped.product_slug == "fly-witus"
    assert fixture_shaped.body == "Save fails"

    wire_shaped = raw_submission_from_json(
        {
            "submissionId": "abc",
            "productSlug": "flashlearnai",
            "formType": "contact-form",
            "submittedAt": "2026-12-01T00:00:00.000Z",
            "body": "hello",
            "priority": "normal",
        }
    )
    assert wire_shaped.submission_id == "abc"
