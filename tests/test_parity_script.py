"""The parity script stops cleanly without keys and never counts a fail-soft as an answer."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import parity
from triage_agent.fail_soft import CLASSIFY_FAILSOFT_PREFIX, PROPOSE_FAILSOFT_PREFIX
from triage_agent.fixtures import load_fixtures


def test_no_provider_exits_2_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert parity.main(["--no-dotenv", "--out-dir", str(out)]) == 2
    assert "No provider chosen" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    ("provider", "key"),
    [
        ("mistral", "MISTRAL_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("google", "GEMINI_API_KEY"),
    ],
)
def test_missing_key_exits_2_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], provider: str, key: str
) -> None:
    out = tmp_path / "out"
    assert parity.main(["--no-dotenv", "--provider", provider, "--out-dir", str(out)]) == 2
    err = capsys.readouterr().err
    assert key in err
    assert "No parity results were produced" in err
    assert not out.exists()


def test_unknown_provider_exits_2(tmp_path: Path) -> None:
    assert parity.main(["--no-dotenv", "--provider", "openai", "--out-dir", str(tmp_path)]) == 2


def test_missing_typescript_repo_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "set-but-unused")
    code = parity.main(
        [
            "--no-dotenv",
            "--provider",
            "mistral",
            "--ts-repo",
            str(tmp_path / "nowhere"),
            "--out-dir",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
    assert "TypeScript agent not found" in capsys.readouterr().err


def test_fail_soft_rows_are_errors() -> None:
    classify_fail = {
        "submissionId": "f1",
        "classification": {"category": "other", "rationale": f"{CLASSIFY_FAILSOFT_PREFIX} 429"},
        "proposedAction": {"type": "no_action", "reasoning": "x"},
    }
    propose_fail = {
        "submissionId": "f2",
        "classification": {"category": "spam", "rationale": "Bulk scam."},
        "proposedAction": {
            "type": "no_action",
            "reasoning": f"{PROPOSE_FAILSOFT_PREFIX} timeout",
        },
    }
    real = {
        "submissionId": "f3",
        "classification": {"category": "spam", "rationale": "Bulk scam."},
        "proposedAction": {"type": "mark_spam", "reasoning": "Spam."},
    }
    assert parity.to_side_result(classify_fail, CLASSIFY_FAILSOFT_PREFIX).error
    assert parity.to_side_result(propose_fail, CLASSIFY_FAILSOFT_PREFIX).error
    assert parity.to_side_result({"submissionId": "f4", "error": "boom"}, "x").error == "boom"
    ok = parity.to_side_result(real, CLASSIFY_FAILSOFT_PREFIX)
    assert (ok.category, ok.action, ok.error) == ("spam", "mark_spam", None)


def test_report_counts_only_rows_where_both_sides_answered() -> None:
    fixtures = load_fixtures()[:3]
    py = [
        parity.SideResult("fixture-01", "support_question", "draft_for_human"),
        parity.SideResult("fixture-02", "bug_report", "escalate_sms"),
        parity.SideResult("fixture-03", error="fail-soft"),
    ]
    ts = [
        parity.SideResult("fixture-01", "support_question", "draft_for_human"),
        parity.SideResult("fixture-02", "bug_report", "draft_for_human"),
        parity.SideResult("fixture-03", "feature_request", "file_in_kb"),
    ]
    report, errors = parity.render_report(fixtures, "mistral", "m", "m", py, ts, with_db=False)
    assert errors == 1
    assert "Comparable rows (both sides produced a real answer): 2 of 3." in report
    assert "Category agreement: 2/2. Action agreement: 1/2." in report
    assert (
        "| 3 | fixture-03 | feature_request | feature_request -> file_in_kb | error | n/a" in report
    )


def test_typescript_side_environ_drops_empty_values() -> None:
    # A .env copied from .env.example leaves `KEY=` lines; an empty value must
    # not reach the TypeScript runner, or it masks the key in .env.local.
    environ = {"MISTRAL_API_KEY": "", "GEMINI_API_KEY": "set", "PATH": "/usr/bin"}
    assert parity.typescript_side_environ(environ) == {
        "GEMINI_API_KEY": "set",
        "PATH": "/usr/bin",
    }
