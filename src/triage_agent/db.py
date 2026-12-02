"""Database access for the tools and the settings read.

Port of ``db/client.ts``, reduced to what the agent core needs. The
TypeScript app keeps one node-postgres pool (``max: 5``) for its whole
lifetime. This port opens a short-lived psycopg connection per tool call
instead, because the CLI is a short-lived process and a pool would only add
background threads to clean up.

Two kinds of connection:

* ``read_only_connection()`` sets the session to READ ONLY, so Postgres
  itself refuses any write. The read-only tools and the settings read use it.
* ``write_connection()`` is used by ``tag_and_file`` only, and only after the
  ``TRIAGE_EXECUTE`` gate has passed.

Both read ``STORAGE_DATABASE_URL``, the same variable name the TypeScript
agent and the SDK port use.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg.rows import dict_row

from triage_agent.env import require_env

CONNECT_TIMEOUT_SECONDS = 10

DictConnection = psycopg.Connection[dict[str, Any]]


def _connect() -> DictConnection:
    return psycopg.connect(
        require_env("STORAGE_DATABASE_URL"),
        connect_timeout=CONNECT_TIMEOUT_SECONDS,
        row_factory=dict_row,
        # Same reason as checkpointer.CLIENT_ENCODING: text must come back as
        # str even on a SQL_ASCII database.
        client_encoding="utf8",
    )


@contextmanager
def read_only_connection() -> Iterator[DictConnection]:
    """A connection whose transactions are READ ONLY."""
    with _connect() as conn:
        conn.read_only = True
        yield conn


@contextmanager
def write_connection() -> Iterator[DictConnection]:
    """A normal read-write connection. Callers must check the execute gate first."""
    with _connect() as conn:
        yield conn
