"""The offline-by-default guard in conftest.py.

Same checks as the TypeScript ``__tests__/offline-guard.test.ts``: no real
credential is visible, and no HTTP request or database connection gets out.
The printed lines say only true or false, never a value, so the run log can
be pasted anywhere.
"""

from __future__ import annotations

import os

import httpx
import psycopg
import pytest

from tests.conftest import BlockedIOError, IOGuard

CHECKED = (
    "STORAGE_DATABASE_URL",
    "STORAGE_DATABASE_URL_UNPOOLED",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "MISTRAL_API_KEY",
    "MOBILE_TEXT_ALERTS_API_KEY",
    "MOBILE_TEXT_ALERTS_RECIPIENTS",
    "LANGSMITH_API_KEY",
    "TRIAGE_EXECUTE",
)


@pytest.mark.parametrize("name", CHECKED)
def test_credential_variables_are_cleared(name: str) -> None:
    empty = not os.environ.get(name)
    print(f"[offline-guard] {name} empty: {empty}")
    assert empty


def test_tracing_is_off() -> None:
    assert os.environ.get("LANGSMITH_TRACING") == "false"


def test_httpx_post_and_clients_are_blocked(guard: IOGuard) -> None:
    with pytest.raises(BlockedIOError):
        httpx.post("https://api.anthropic.com/v1/messages")
    with httpx.Client() as client, pytest.raises(BlockedIOError):
        client.get("https://generativelanguage.googleapis.com/")
    assert guard.http_attempts == [
        "https://api.anthropic.com/v1/messages",
        "generativelanguage.googleapis.com",
    ]


async def _async_get() -> None:
    async with httpx.AsyncClient() as client:
        await client.get("https://api.mistral.ai/")


def test_httpx_async_client_is_blocked() -> None:
    import asyncio

    with pytest.raises(BlockedIOError):
        asyncio.run(_async_get())


def test_postgres_connections_are_blocked(guard: IOGuard) -> None:
    with pytest.raises(BlockedIOError):
        psycopg.connect("postgresql://u:p@127.0.0.1:1/x")
    with pytest.raises(BlockedIOError):
        psycopg.Connection.connect("postgresql://u:p@127.0.0.1:1/x")
    assert len(guard.db_attempts) == 2
