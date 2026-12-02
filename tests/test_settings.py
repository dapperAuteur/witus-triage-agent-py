"""Runtime settings resolution (port of lib/settings.ts, read path only)."""

from __future__ import annotations

import pytest

from tests.conftest import IOGuard
from triage_agent import settings
from triage_agent.model_config import DEFAULT_MODELS


def test_no_row_defaults(guard: IOGuard) -> None:
    resolved = settings.resolve_settings(None)
    assert resolved.provider == "google"
    assert resolved.temperature == 0
    assert resolved.max_tokens == 1024
    assert resolved.tracing_enabled is False
    assert resolved.models == DEFAULT_MODELS


def test_no_row_with_anthropic_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert settings.resolve_settings(None).provider == "anthropic"


def test_row_values_and_model_merge() -> None:
    row = {
        "provider": "mistral",
        "models": {"mistral": {"propose": "mistral-large-latest"}, "bogus": {"x": "y"}},
        "temperature": 0.2,
        "max_tokens": 512,
        "tracing_enabled": False,
    }
    resolved = settings.resolve_settings(row)
    assert resolved.provider == "mistral"
    assert resolved.models["mistral"]["propose"] == "mistral-large-latest"
    assert resolved.models["mistral"]["classify"] == DEFAULT_MODELS["mistral"]["classify"]
    assert "bogus" not in resolved.models
    assert resolved.temperature == 0.2
    assert resolved.max_tokens == 512


def test_invalid_stored_provider_falls_back_to_key_default() -> None:
    row = {"provider": "openai", "models": {}, "temperature": 0, "max_tokens": 1024}
    row["tracing_enabled"] = True
    assert settings.resolve_settings(row).provider == "google"


def test_env_override_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIAGE_LLM_PROVIDER", "Ollama")
    assert settings.provider_override() == "ollama"
    assert settings.get_settings().provider == "ollama"
    monkeypatch.setenv("TRIAGE_LLM_PROVIDER", "nope")
    assert settings.provider_override() is None


def test_read_row_failure_returns_none(monkeypatch: pytest.MonkeyPatch, guard: IOGuard) -> None:
    assert settings.read_row() is None  # no URL set
    monkeypatch.setenv("STORAGE_DATABASE_URL", "postgresql://nobody@db.invalid/x")
    assert settings.read_row() is None  # connect blocked by the guard
    assert guard.db_attempts == ["postgresql://nobody@db.invalid/x"]


def test_get_settings_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def counting_read() -> None:
        calls.append(1)
        return None

    monkeypatch.setattr(settings, "read_row", counting_read)
    settings.get_settings()
    settings.get_settings()
    assert len(calls) == 1
    settings.invalidate_settings_cache()
    settings.get_settings()
    assert len(calls) == 2
