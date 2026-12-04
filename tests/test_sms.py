"""send_sms: a send needs a message id, a dry run is not a success, and the
idempotency key reaches the provider (guardrail gaps W4 and W5).

Port of the TypeScript ``__tests__/lib/sms.test.ts``. ``httpx.post`` is a
stub and every credential is a fake set by the test, so nothing leaves the
machine.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from tests.conftest import IOGuard
from triage_agent import sms

KEY = "a1b2c3d4e5f60718293a4b5c6d7e8f90"


class FakePost:
    """Records each call and answers with one scripted response."""

    def __init__(self, status: int, body: Any = None) -> None:
        self.status = status
        self.body = body
        self.calls: list[dict[str, Any]] = []

    def __call__(self, url: str, **kwargs: Any) -> httpx.Response:
        self.calls.append({"url": url, **kwargs})
        request = httpx.Request("POST", url)
        if self.body is None:
            return httpx.Response(self.status, request=request)
        return httpx.Response(self.status, json=self.body, request=request)


@pytest.fixture
def configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOBILE_TEXT_ALERTS_API_KEY", "fake-test-key")
    monkeypatch.setenv("MOBILE_TEXT_ALERTS_RECIPIENTS", '["+15555550100"]')


def stub(monkeypatch: pytest.MonkeyPatch, status: int, body: Any = None) -> FakePost:
    fake = FakePost(status, body)
    monkeypatch.setattr(httpx, "post", fake)
    return fake


def test_dry_run_not_success_when_key_missing_outside_production(guard: IOGuard) -> None:
    result = sms.send_sms("hi", request_id=KEY)
    assert (result.ok, result.status) == (False, "dry_run")
    assert guard.http_attempts == []


def test_fails_when_key_missing_in_production(
    monkeypatch: pytest.MonkeyPatch, guard: IOGuard
) -> None:
    monkeypatch.setenv("VERCEL_ENV", "production")
    result = sms.send_sms("hi", request_id=KEY)
    assert (result.ok, result.status) == (False, "failed")
    assert guard.http_attempts == []


@pytest.mark.usefixtures("configured")
def test_counts_a_send_only_with_a_message_id_and_sends_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post = stub(
        monkeypatch, 200, {"success": True, "data": {"messageId": "mta-123", "totalSent": 1}}
    )
    result = sms.send_sms("hi", request_id=KEY)
    assert result == sms.SmsResult(ok=True, status="sent", message_id="mta-123", request_id=KEY)
    assert post.calls[0]["headers"]["X-Request-Id"] == KEY


@pytest.mark.usefixtures("configured")
def test_a_2xx_without_a_message_id_is_not_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    stub(monkeypatch, 200, {"success": True, "data": {}})
    result = sms.send_sms("hi", request_id=KEY)
    assert (result.ok, result.status, result.detail) == (False, "failed", "mta-no-message-id")


@pytest.mark.usefixtures("configured")
def test_a_409_for_the_same_key_is_a_duplicate_not_a_new_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub(monkeypatch, 409)
    result = sms.send_sms("hi", request_id=KEY)
    assert (result.ok, result.status) == (False, "duplicate")
    assert result.message_id is None


@pytest.mark.usefixtures("configured")
def test_an_error_status_is_failed_with_the_provider_type(monkeypatch: pytest.MonkeyPatch) -> None:
    stub(monkeypatch, 401, {"type": "unauthorized", "message": "bad key"})
    result = sms.send_sms("hi", request_id=KEY)
    assert (result.ok, result.status, result.detail) == (False, "failed", "unauthorized")


@pytest.mark.usefixtures("configured")
@pytest.mark.parametrize("bad", ["not-alpha-numeric!", "", "a" * 65])
def test_refuses_a_non_alphanumeric_request_id_without_calling_the_provider(
    guard: IOGuard, bad: str
) -> None:
    result = sms.send_sms("hi", request_id=bad)
    assert (result.ok, result.status, result.detail) == (False, "failed", "invalid-request-id")
    assert guard.http_attempts == []


@pytest.mark.usefixtures("configured")
def test_a_random_alphanumeric_id_when_none_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    post = stub(monkeypatch, 200, {"data": {"messageId": "mta-9"}})
    result = sms.send_sms("hi")
    sent_id = post.calls[0]["headers"]["X-Request-Id"]
    assert sms.REQUEST_ID_RE.match(sent_id)
    assert result.request_id == sent_id
