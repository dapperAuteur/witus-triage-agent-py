"""The LangGraph checkpointers: Postgres for real runs, in-memory for tests.

Port of ``agent/checkpointer.ts``. The Postgres checkpointer is what makes the
human-in-the-loop pause durable. When the graph hits ``interrupt()`` in
``human_approval``, the checkpointer saves the full graph state to Postgres.
A later process can resume the same thread, even after a restart.

The checkpointer owns its own tables (``checkpoints``, ``checkpoint_writes``,
``checkpoint_blobs``, ``checkpoint_migrations``), created by ``setup()``.

Connection details follow the Module 0 notebook in the TypeScript repo
(``docs/course/module-0-durable-hitl``): a psycopg pool with
``autocommit=True`` and ``prepare_threshold=0``. ``row_factory=dict_row`` is
what ``PostgresSaver.from_conn_string`` sets too. It reads the unpooled URL
first, because ``setup()`` runs DDL, the same as the TypeScript code.

Serializer: graph state holds pydantic models. LangGraph's msgpack
serializer is told exactly which classes it may rebuild from a checkpoint
(``STATE_MODEL_CLASSES``), so loading a checkpoint never constructs an
unexpected type.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from triage_agent.env import MissingEnvError, optional_env
from triage_agent.schemas import STATE_MODEL_CLASSES

# The TypeScript checkpointer uses a pg.Pool with max 3. psycopg_pool's
# default min_size is 4, so min_size must be set too.
POOL_MIN_SIZE = 1

# A database created under the C locale defaults to SQL_ASCII. psycopg then
# returns text columns as bytes, and PostgresSaver ends up writing resumed
# checkpoints under a bytes-shaped thread id, so a resume in a new process
# silently starts a different thread. Found on 2026-12-01 against a fresh
# `initdb` cluster. Asking for UTF8 on the client side fixes it and changes
# nothing on a UTF8 database.
CLIENT_ENCODING = "utf8"
POOL_MAX_SIZE = 3


def make_serializer() -> JsonPlusSerializer:
    """A serializer that may rebuild only this package's state models."""
    allowed = [(cls.__module__, cls.__name__) for cls in STATE_MODEL_CLASSES]
    return JsonPlusSerializer(allowed_msgpack_modules=allowed)


def make_memory_checkpointer() -> InMemorySaver:
    """In-process checkpointer. Lives only as long as this Python object."""
    return InMemorySaver(serde=make_serializer())


def checkpointer_url() -> str:
    url = optional_env("STORAGE_DATABASE_URL_UNPOOLED") or optional_env("STORAGE_DATABASE_URL")
    if not url:
        raise MissingEnvError(
            "STORAGE_DATABASE_URL_UNPOOLED (or STORAGE_DATABASE_URL) is required "
            "for the LangGraph checkpointer."
        )
    return url


class _Cache:
    pool: ConnectionPool[Any] | None = None
    saver: PostgresSaver | None = None
    setup_done: bool = False


_cache = _Cache()


def get_checkpointer() -> PostgresSaver:
    """The Postgres checkpointer, running its one-time ``setup()`` on first use."""
    if _cache.pool is None:
        _cache.pool = ConnectionPool(
            conninfo=checkpointer_url(),
            min_size=POOL_MIN_SIZE,
            max_size=POOL_MAX_SIZE,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
                "client_encoding": CLIENT_ENCODING,
            },
            open=True,
        )
    if _cache.saver is None:
        _cache.saver = PostgresSaver(_cache.pool, serde=make_serializer())
    if not _cache.setup_done:
        _cache.saver.setup()
        _cache.setup_done = True
    return _cache.saver


def get_checkpointer_pool() -> ConnectionPool[Any]:
    """The checkpointer's connection pool (claims.py shares it)."""
    get_checkpointer()
    if _cache.pool is None:  # pragma: no cover - get_checkpointer always sets it
        raise RuntimeError("checkpointer pool was not created")
    return _cache.pool


def close_checkpointer() -> None:
    """Close the checkpointer's pool. Call before the process exits."""
    if _cache.pool is not None:
        _cache.pool.close()
    _cache.pool = None
    _cache.saver = None
    _cache.setup_done = False
