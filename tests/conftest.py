"""Shared test setup. Every test runs offline by default.

The autouse fixture below:

* clears every environment variable the agent reads, so a developer's shell
  or ``.env`` cannot leak keys or database URLs into the suite;
* replaces ``psycopg.connect`` and ``httpx.post`` with functions that record
  the attempt and raise, so no test can reach a database or send a text by
  accident. Tests that need to see those calls read ``guard.db_attempts`` and
  ``guard.http_attempts``.

The live Postgres test (``test_live_postgres.py``) opts out explicitly.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest

from tests.fakes import FakeStructuredChatModel, scripted_model
from triage_agent import settings, with_fallback
from triage_agent.env import KNOWN_VARS
from triage_agent.schemas import Classification, Enrichment, RawSubmission


class BlockedIOError(RuntimeError):
    """Raised when offline code tries to open a connection or send a request."""


@dataclass
class IOGuard:
    db_attempts: list[str] = field(default_factory=list)
    http_attempts: list[str] = field(default_factory=list)


@pytest.fixture(autouse=True)
def guard(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[IOGuard]:
    io = IOGuard()
    for name in (*KNOWN_VARS, "LANGSMITH_API_KEY", "VERCEL_ENV", "LANGGRAPH_STRICT_MSGPACK"):
        monkeypatch.delenv(name, raising=False)
    settings.invalidate_settings_cache()

    if request.node.get_closest_marker("live_postgres") is None:
        import httpx
        import psycopg

        def blocked_connect(conninfo: str = "", *args: Any, **kwargs: Any) -> Any:
            io.db_attempts.append(conninfo)
            raise BlockedIOError("psycopg.connect is blocked in offline tests")

        def blocked_post(url: str, *args: Any, **kwargs: Any) -> Any:
            io.http_attempts.append(url)
            raise BlockedIOError("httpx.post is blocked in offline tests")

        def blocked_cls_connect(cls: type, conninfo: str = "", *args: Any, **kwargs: Any) -> Any:
            return blocked_connect(conninfo)

        monkeypatch.setattr(psycopg, "connect", blocked_connect)
        monkeypatch.setattr(psycopg.Connection, "connect", classmethod(blocked_cls_connect))
        monkeypatch.setattr(httpx, "post", blocked_post)

    yield io
    settings.invalidate_settings_cache()


@pytest.fixture
def use_model(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Route every node's model through a fake. Returns a setter.

    It replaces the model factory that ``build_structured_model_with_fallback``
    calls, so the real structured-output and fallback wiring still runs.
    """

    def install(model: FakeStructuredChatModel | None = None) -> FakeStructuredChatModel:
        fake = model or scripted_model()
        monkeypatch.setattr(
            with_fallback,
            "build_chat_model",
            lambda node, **kwargs: fake,
        )
        return fake

    return install


@pytest.fixture
def raw() -> RawSubmission:
    return RawSubmission(
        submission_id="test-submission",
        product_slug="flashlearnai",
        form_type="contact-form",
        submitted_at="2026-12-01T00:00:00.000Z",
        body="How do I reset my review streak? I missed a couple of days.",
        contact_email="rosa.lim@example.com",
        priority="normal",
    )


@pytest.fixture
def classification() -> Classification:
    return Classification(
        category="support_question",
        confidence=0.92,
        rationale="The sender is asking how to use a feature; nothing is broken.",
    )


@pytest.fixture
def enrichment() -> Enrichment:
    return Enrichment(past_submissions=[], product_status="green", customer_tenure="new")
