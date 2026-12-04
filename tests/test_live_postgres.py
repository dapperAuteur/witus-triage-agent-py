"""Live durability test against a LOCAL throwaway Postgres. Skipped by default.

Run it with a database you can throw away:

    TRIAGE_TEST_DATABASE_URL=postgresql://postgres@localhost:5434/triage_py \\
        uv run pytest -m live_postgres -v

Safety rails:

* Skipped unless ``TRIAGE_TEST_DATABASE_URL`` is set.
* Refuses any host other than localhost, 127.0.0.1, or ::1, so it cannot be
  pointed at a hosted database by mistake.
* No API keys are passed to the subprocesses, ``TRIAGE_EXECUTE`` is never
  set, and ``STORAGE_DATABASE_URL`` (the variable the tools use) is left
  unset for the CLI runs. The only writes are LangGraph's own checkpoint
  rows, the CLI's ``triage_decision_claims`` table and rows (claims.py), and
  the ``CREATE TABLE IF NOT EXISTS`` statements in ``sql/local-schema.sql``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import psycopg
import pytest
from langgraph.types import Command
from psycopg.conninfo import conninfo_to_dict

from tests.fakes import scripted_model
from triage_agent import checkpointer, db, settings
from triage_agent.graph import build_triage_graph
from triage_agent.schemas import RawSubmission
from triage_agent.tools.get_product_status import GetProductStatusInput, run_get_product_status
from triage_agent.tools.search_past_submissions import (
    SearchPastSubmissionsInput,
    run_search_past_submissions,
)

URL = os.environ.get("TRIAGE_TEST_DATABASE_URL", "")
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
REPO = Path(__file__).resolve().parents[1]

pytestmark = [
    pytest.mark.live_postgres,
    pytest.mark.skipif(not URL, reason="TRIAGE_TEST_DATABASE_URL is not set"),
]


@pytest.fixture(scope="module", autouse=True)
def local_only() -> None:
    host = conninfo_to_dict(URL).get("host") or "localhost"
    if host not in LOCAL_HOSTS:
        pytest.fail(f"Refusing to run against non-local host {host!r}. Use a throwaway local DB.")


def cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "STORAGE_DATABASE_URL_UNPOOLED": URL,
        "PYTHONUNBUFFERED": "1",
    }
    return subprocess.run(
        [sys.executable, "-m", "triage_agent.cli", *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO / "tests",  # no .env here, so none is loaded
        timeout=120,
        check=False,
    )


def test_pause_in_one_process_resume_in_another() -> None:
    thread_id = str(uuid.uuid4())

    first = cli("run", "--fixture", "fixture-04", "--thread-id", thread_id)
    print(first.stdout)
    assert first.returncode == 0, first.stderr
    assert "paused at: human_approval" in first.stdout
    assert "checkpointer: postgres" in first.stdout

    second = cli("resume", "--thread-id", thread_id, "--decision", "approved", "--note", "ok")
    print(second.stdout)
    assert second.returncode == 0, second.stderr
    assert "resumed from: postgres checkpoint" in second.stdout
    assert "next: (finished)" in second.stdout
    assert '"result": "success"' in second.stdout
    assert '"operatorNote": "ok"' in second.stdout
    assert '"decidedBy": "unknown: no session identity at decision time"' in second.stdout

    # A third process reads the finished thread back. (On a SQL_ASCII database
    # without client_encoding=utf8 this is where it went wrong: the resumed
    # checkpoints landed under a different thread id.)
    shown = cli("show", "--thread-id", thread_id)
    print(shown.stdout)
    assert shown.returncode == 0, shown.stderr
    assert "next: (finished)" in shown.stdout
    assert '"decision": "approved"' in shown.stdout
    assert "decision record:" in shown.stdout

    third = cli("resume", "--thread-id", thread_id, "--decision", "rejected")
    assert third.returncode == 1
    assert "not waiting for approval" in third.stderr

    with psycopg.connect(URL) as conn:
        row = conn.execute(
            "SELECT count(*) FROM checkpoints WHERE thread_id = %s", (thread_id,)
        ).fetchone()
    assert row is not None
    assert row[0] >= 2


def test_in_process_with_fresh_pools_and_fake_model(
    monkeypatch: pytest.MonkeyPatch, use_model: Any, raw: RawSubmission
) -> None:
    monkeypatch.setenv("STORAGE_DATABASE_URL_UNPOOLED", URL)
    use_model(scripted_model(action="file_in_kb"))
    cfg: Any = {"configurable": {"thread_id": str(uuid.uuid4())}}

    build_triage_graph(checkpointer.get_checkpointer()).invoke({"raw_submission": raw}, cfg)
    checkpointer.close_checkpointer()  # drop every connection; only Postgres remembers

    graph = build_triage_graph(checkpointer.get_checkpointer())
    try:
        paused = graph.get_state(cfg)
        assert paused.next == ("human_approval",)
        assert paused.values["proposed_action"].type == "file_in_kb"
        final = graph.invoke(
            Command(resume={"decision": "edited", "editedPayload": {"folder": "ideas"}}), cfg
        )
        assert graph.get_state(cfg).next == ()
    finally:
        checkpointer.close_checkpointer()
    assert final["approval"].edited_payload == {"folder": "ideas"}
    assert final["execution"].result == "success"


def test_read_tools_and_read_only_guard_on_local_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    schema = (REPO / "sql" / "local-schema.sql").read_text(encoding="utf-8")
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(schema.encode("utf-8"))

    monkeypatch.setenv("STORAGE_DATABASE_URL", URL)
    assert (
        run_search_past_submissions(SearchPastSubmissionsInput(contactEmail="x@example.com")) == []
    )
    status = run_get_product_status(GetProductStatusInput(productSlug="flashlearnai"))
    assert status.status == "green"
    settings.invalidate_settings_cache()
    assert settings.read_row() is None  # the table exists and has no row

    with (
        pytest.raises(psycopg.errors.ReadOnlySqlTransaction),
        db.read_only_connection() as conn,
    ):
        conn.execute("INSERT INTO app_settings (id) VALUES (%s)", ("never-written",))
