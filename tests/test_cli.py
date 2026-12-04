"""CLI behavior that does not need a database (Postgres paths are in the live test)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.fakes import FakeStructuredChatModel, scripted_model
from triage_agent import cli


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    # Never let a developer's .env leak into CLI tests.
    monkeypatch.setattr(cli, "load_dotenv_file", lambda: None)


def test_fixtures_lists_all(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["fixtures"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 25
    assert lines[0].startswith("fixture-01")


def test_run_memory_pauses_and_prints_request(
    use_model: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    use_model(scripted_model(category="spam", action="mark_spam"))
    assert cli.main(["run", "--fixture", "fixture-05", "--memory", "--thread-id", "t-1"]) == 0
    out = capsys.readouterr().out
    assert "thread_id: t-1" in out
    assert "paused at: human_approval" in out
    assert "degraded: no" in out
    assert "TRIAGE_EXECUTE is off" in out
    request = json.loads(out[out.index("{") :])
    assert request["proposedAction"]["type"] == "mark_spam"
    assert request["classification"]["category"] == "spam"


def test_run_reports_a_degraded_run(
    use_model: Any, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """Guardrail gap W2: a fail-soft run reaches the queue but is not healthy."""
    use_model(
        FakeStructuredChatModel(
            answers={
                "classify_submission": RuntimeError("429 quota"),
                "propose_action": RuntimeError("429 quota"),
            }
        )
    )
    assert cli.main(["run", "--fixture", "fixture-05", "--memory", "--thread-id", "t-2"]) == 0
    out = capsys.readouterr().out
    assert "paused at: human_approval" in out
    assert "degraded: yes (classify, propose fell back to a fail-soft default" in out
    assert "[triage] run degraded run=t-2 nodes=classify,propose" in caplog.text


def test_run_from_json_file(
    use_model: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    use_model(scripted_model(action="file_in_kb"))
    path = tmp_path / "sub.json"
    path.write_text(
        json.dumps(
            {
                "source": "centenarianos",
                "formType": "contact-form",
                "priority": "normal",
                "payload": {"subject": "Idea", "message": "Shared goals please"},
            }
        )
    )
    assert cli.main(["run", "--file", str(path), "--memory"]) == 0
    assert "submission: file (centenarianos)" in capsys.readouterr().out


def test_postgres_commands_fail_cleanly_without_a_url(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["resume", "--thread-id", "x", "--decision", "approved"]) == 1
    assert "STORAGE_DATABASE_URL" in capsys.readouterr().err
    assert cli.main(["show", "--thread-id", "x"]) == 1


@pytest.mark.parametrize(
    "extra",
    [
        ["--edited-payload", "[1, 2]"],
        ["--edited-payload", "not json"],
    ],
)
def test_bad_decision_is_rejected_before_any_resume(
    extra: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["resume", "--thread-id", "x", "--decision", "edited", *extra])
    assert code == 1
    err = capsys.readouterr().err
    assert "STORAGE_DATABASE_URL" not in err  # failed on validation, before the checkpointer


def test_unknown_decision_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["resume", "--thread-id", "x", "--decision", "maybe"])
    assert exc.value.code == 2
