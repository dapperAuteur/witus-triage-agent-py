"""Read-only tools: SQL semantics, READ ONLY sessions, output shapes.

A fake connection stands in for Postgres, so these tests check the exact
SQL and parameters each tool sends and what it does with the rows.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from triage_agent import db
from triage_agent.tools import get_product_status as gps
from triage_agent.tools import search_past_submissions as sps

UUID = "3f2b8c1e-0d4a-4c3b-9a7e-1f2e3d4c5b6a"


class FakeCursor:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def fetchall(self) -> list[dict[str, Any]]:
        return self.rows

    def fetchone(self) -> dict[str, Any] | None:
        return self.rows[0] if self.rows else None


class FakeConnection:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.read_only = False
        self.executed: list[tuple[str, tuple[Any, ...]]] = []

    def execute(self, sql: str, params: tuple[Any, ...]) -> FakeCursor:
        self.executed.append((sql, params))
        return FakeCursor(self.rows)

    def __enter__(self) -> FakeConnection:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.fixture
def fake_conn(monkeypatch: pytest.MonkeyPatch) -> Any:
    def install(rows: list[dict[str, Any]]) -> FakeConnection:
        conn = FakeConnection(rows)
        monkeypatch.setattr(db, "_connect", lambda: conn)
        return conn

    return install


def test_read_only_connection_sets_read_only(fake_conn: Any) -> None:
    conn = fake_conn([])
    with db.read_only_connection() as c:
        assert c is conn
        assert conn.read_only is True


def test_search_sql_excludes_only_uuid_ids() -> None:
    sql, params = sps.build_query(
        sps.SearchPastSubmissionsInput(contactEmail="a@b.c", excludeSubmissionId=UUID)
    )
    assert "AND id <> %s" in sql
    assert params == ("a@b.c", UUID, 5)

    sql, params = sps.build_query(
        sps.SearchPastSubmissionsInput(contactEmail="a@b.c", excludeSubmissionId="fixture-01")
    )
    assert "<>" not in sql
    assert params == ("a@b.c", 5)
    assert sql.endswith("ORDER BY received_at DESC LIMIT %s")


def test_search_maps_rows(fake_conn: Any) -> None:
    received = datetime(2026, 11, 30, 15, 4, 5, 123456, tzinfo=UTC)
    conn = fake_conn(
        [
            {"id": UUID, "payload": {"subject": "  Streak help  "}, "received_at": received},
            {"id": "x", "payload": {"message": "a\n\n b " + "z" * 200}, "received_at": received},
            {"id": "y", "payload": {"other": 1}, "received_at": received},
        ]
    )
    result = sps.search_past_submissions.invoke({"contactEmail": "a@b.c", "limit": 3})
    assert conn.read_only is True
    assert result[0] == {"id": UUID, "summary": "Streak help", "date": "2026-11-30T15:04:05.123Z"}
    assert result[1]["summary"].startswith("a b zzz")
    assert result[1]["summary"].endswith("...")
    assert len(result[1]["summary"]) == 140
    assert result[2]["summary"] == "(no readable content)"


def test_summarize_payload_subject_cut_at_140() -> None:
    assert sps.summarize_payload({"subject": "s" * 200}) == "s" * 140
    assert sps.summarize_payload("not a dict") == "(no readable content)"
    assert sps.summarize_payload({"subject": "   ", "message": "m"}) == "m"


@pytest.mark.parametrize(
    ("count", "status", "note"),
    [
        (0, "green", "No bug reports triaged for fly-witus in the last 7 days."),
        (1, "yellow", "1 bug report(s) triaged for fly-witus in the last 7 days."),
        (2, "yellow", "2 bug report(s) triaged for fly-witus in the last 7 days."),
        (3, "red", "3 bug reports triaged for fly-witus in the last 7 days."),
    ],
)
def test_product_status_thresholds(fake_conn: Any, count: int, status: str, note: str) -> None:
    conn = fake_conn([{"bug_count": count}])
    result = gps.get_product_status.invoke({"productSlug": "fly-witus"})
    assert result == {"status": status, "note": note}
    assert conn.read_only is True
    sql, params = conn.executed[0]
    assert sql == gps.QUERY
    assert "triage_runs.classification ->> 'category' = 'bug_report'" in sql
    assert params[0] == "fly-witus"
    since = params[1]
    assert isinstance(since, datetime)
    assert abs((datetime.now(UTC) - since) - timedelta(days=7)) < timedelta(seconds=5)
