"""Dry-run guards: the mutating tools cannot write or send without TRIAGE_EXECUTE=true.

The autouse ``guard`` fixture makes any ``psycopg.connect`` or ``httpx.post``
raise and records the attempt. These tests set a (fake) database URL and SMS
credentials, so the only thing standing between the tool and the outside
world is the gate.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.conftest import BlockedIOError, IOGuard
from triage_agent import sms
from triage_agent.env import execute_enabled
from triage_agent.tools.escalate_sms import EscalateSmsInput, escalate_sms, run_escalate_sms
from triage_agent.tools.tag_and_file import TagAndFileInput, run_tag_and_file, tag_and_file

UUID = "3f2b8c1e-0d4a-4c3b-9a7e-1f2e3d4c5b6a"
KEY = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
FAKE_DB = "postgresql://nobody@db.invalid:5432/never"


@pytest.fixture
def armed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Everything a real write or send would need, except the gate."""
    monkeypatch.setenv("STORAGE_DATABASE_URL", FAKE_DB)
    monkeypatch.setenv("MOBILE_TEXT_ALERTS_API_KEY", "not-a-real-key")
    monkeypatch.setenv("MOBILE_TEXT_ALERTS_RECIPIENTS", '["+15550000000"]')


@pytest.mark.parametrize("value", [None, "", "false", "1", "yes", "TRUE", "True", " true"])
def test_gate_is_off_unless_exactly_true(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("TRIAGE_EXECUTE", raising=False)
    else:
        monkeypatch.setenv("TRIAGE_EXECUTE", value)
    assert execute_enabled() is False


def test_gate_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIAGE_EXECUTE", "true")
    assert execute_enabled() is True


@pytest.mark.usefixtures("armed")
@pytest.mark.parametrize("value", [None, "false", "1"])
def test_tag_and_file_is_dry_run_without_gate(
    monkeypatch: pytest.MonkeyPatch, guard: IOGuard, value: str | None
) -> None:
    if value is not None:
        monkeypatch.setenv("TRIAGE_EXECUTE", value)
    result = run_tag_and_file(TagAndFileInput(submissionId=UUID, tags=["spam"], folder="spam"))
    assert result.success is True
    assert result.dryRun is True
    via_tool = tag_and_file.invoke({"submissionId": UUID, "tags": ["x"], "folder": "f"})
    assert via_tool == {"success": True, "dryRun": True}
    assert guard.db_attempts == []


@pytest.mark.usefixtures("armed")
def test_escalate_sms_is_dry_run_without_gate(
    monkeypatch: pytest.MonkeyPatch, guard: IOGuard
) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(sms, "send_sms", lambda *a, **k: calls.append((a, k)))
    result = run_escalate_sms(EscalateSmsInput(message="urgent", reason="test", idempotencyKey=KEY))
    # A dry run is not a send, so it is not a success (W5).
    assert result.success is False
    assert result.status == "dry_run"
    assert result.dryRun is True
    assert escalate_sms.invoke({"message": "m", "reason": "r", "idempotencyKey": KEY}) == {
        "success": False,
        "status": "dry_run",
        "detail": "triage-execute-off",
        "dryRun": True,
    }
    assert calls == []
    assert guard.http_attempts == []


@pytest.mark.usefixtures("armed")
def test_with_gate_tag_and_file_reaches_the_database(
    monkeypatch: pytest.MonkeyPatch, guard: IOGuard
) -> None:
    """Proves the gate is the only thing that stopped the write above.

    The connection attempt is intercepted by the guard and fails, so nothing
    is written anywhere.
    """
    monkeypatch.setenv("TRIAGE_EXECUTE", "true")
    with pytest.raises(BlockedIOError):
        run_tag_and_file(TagAndFileInput(submissionId=UUID, tags=["spam"], folder="spam"))
    assert guard.db_attempts == [FAKE_DB]


@pytest.mark.usefixtures("armed")
def test_with_gate_non_uuid_id_never_connects(
    monkeypatch: pytest.MonkeyPatch, guard: IOGuard
) -> None:
    monkeypatch.setenv("TRIAGE_EXECUTE", "true")
    result = run_tag_and_file(TagAndFileInput(submissionId="fixture-05", tags=[], folder="spam"))
    assert result.success is False
    assert result.dryRun is False
    assert guard.db_attempts == []


@pytest.mark.usefixtures("armed")
def test_with_gate_escalate_reaches_the_sms_api(
    monkeypatch: pytest.MonkeyPatch, guard: IOGuard
) -> None:
    monkeypatch.setenv("TRIAGE_EXECUTE", "true")
    result = run_escalate_sms(EscalateSmsInput(message="urgent", reason="test", idempotencyKey=KEY))
    # The guard blocked the HTTP call; send_sms turns that into a failure.
    assert result.success is False
    assert result.status == "failed"
    assert result.detail == "mta-fetch-BlockedIOError"
    assert result.dryRun is False
    assert guard.http_attempts == [sms.MTA_ENDPOINT]


def test_sms_without_credentials_is_a_dry_run_not_a_success(guard: IOGuard) -> None:
    assert sms.send_sms("hello") == sms.SmsResult(ok=False, status="dry_run", detail="dry-run")
    assert guard.http_attempts == []


def test_sms_refuses_in_production_without_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERCEL_ENV", "production")
    assert sms.send_sms("hello") == sms.SmsResult(
        ok=False, status="failed", detail="mta creds missing in production"
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, []),
        ("not json", []),
        ('{"a": 1}', []),
        ('["+15551234567", "5551234567", "+1", 7]', ["+15551234567"]),
    ],
)
def test_parse_recipients(raw: str | None, expected: list[str]) -> None:
    assert sms.parse_recipients(raw) == expected
