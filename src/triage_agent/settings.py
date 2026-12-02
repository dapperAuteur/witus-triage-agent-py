"""Runtime LLM settings: provider, per-node model ids, generation defaults.

Port of the read path of ``lib/settings.ts``. The TypeScript app stores one
singleton row in ``app_settings`` and edits it from its ``/admin`` page. This
port only reads that row (in a READ ONLY transaction). Writing settings is the
admin UI's job and stays in the TypeScript repo.

Resolution order, highest priority first:

1. ``TRIAGE_LLM_PROVIDER`` env var (provider only).
2. The ``app_settings`` row.
3. Built-in defaults (``DEFAULT_MODELS`` and the constants below).

``get_settings()`` is cached for 10 seconds, the same as the TypeScript code.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any, cast

from triage_agent.env import optional_env
from triage_agent.model_config import (
    DEFAULT_MODELS,
    TRIAGE_PROVIDERS,
    TriageLlmProvider,
    TriageNode,
    is_provider,
)

SETTINGS_ID = "singleton"
CACHE_TTL_SECONDS = 10.0
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 1024

ModelMatrix = dict[TriageLlmProvider, dict[TriageNode, str]]


@dataclass(frozen=True)
class TriageSettings:
    provider: TriageLlmProvider
    models: ModelMatrix
    temperature: float
    max_tokens: int
    tracing_enabled: bool


def merged_models(stored: dict[str, Any]) -> ModelMatrix:
    """Built-in defaults with the stored row's per-provider slots spread on top."""
    out: ModelMatrix = {}
    for provider in TRIAGE_PROVIDERS:
        slot = stored.get(provider)
        overrides = slot if isinstance(slot, dict) else {}
        out[provider] = {**DEFAULT_MODELS[provider], **overrides}
    return out


def keys_default_provider() -> TriageLlmProvider:
    """Default provider when there is no stored row, from whichever key is set."""
    return "anthropic" if optional_env("ANTHROPIC_API_KEY") else "google"


def resolve_settings(row: dict[str, Any] | None) -> TriageSettings:
    """Settings from an ``app_settings`` row, or defaults when the row is absent.

    Pure: it does not apply the env override. See ``get_settings``.
    """
    stored_models = row.get("models") if row else None
    stored = stored_models if isinstance(stored_models, dict) else {}
    stored_provider = row.get("provider") if row else None
    provider: TriageLlmProvider = (
        cast(TriageLlmProvider, stored_provider)
        if isinstance(stored_provider, str) and is_provider(stored_provider)
        else keys_default_provider()
    )
    temperature = row.get("temperature") if row else None
    max_tokens = row.get("max_tokens") if row else None
    return TriageSettings(
        provider=provider,
        models=merged_models(stored),
        temperature=float(temperature) if temperature is not None else DEFAULT_TEMPERATURE,
        max_tokens=int(max_tokens) if max_tokens is not None else DEFAULT_MAX_TOKENS,
        tracing_enabled=(
            bool(row["tracing_enabled"]) if row else bool(optional_env("LANGSMITH_API_KEY"))
        ),
    )


def provider_override() -> TriageLlmProvider | None:
    """The ``TRIAGE_LLM_PROVIDER`` override, or None when unset or invalid."""
    value = (optional_env("TRIAGE_LLM_PROVIDER") or "").lower()
    return cast(TriageLlmProvider, value) if is_provider(value) else None


def read_row() -> dict[str, Any] | None:
    """Read the singleton row. Any failure (no URL, table missing) returns None."""
    try:
        from triage_agent.db import read_only_connection

        with read_only_connection() as conn:
            found = conn.execute(
                "SELECT id, provider, models, temperature, max_tokens, tracing_enabled "
                "FROM app_settings WHERE id = %s LIMIT 1",
                (SETTINGS_ID,),
            ).fetchone()
        return dict(found) if found else None
    except Exception:
        # Table missing (pre-migration) or DB unreachable: fall back to defaults.
        return None


def get_stored_settings() -> TriageSettings:
    """Settings exactly as stored, with no env override."""
    return resolve_settings(read_row())


_cache: tuple[TriageSettings, float] | None = None


def get_settings() -> TriageSettings:
    """Effective settings (env override applied), cached for CACHE_TTL_SECONDS."""
    global _cache
    now = time.monotonic()
    if _cache is not None and now - _cache[1] < CACHE_TTL_SECONDS:
        return _cache[0]
    stored = get_stored_settings()
    override = provider_override()
    value = replace(stored, provider=override) if override else stored
    _cache = (value, now)
    return value


def invalidate_settings_cache() -> None:
    """Drop the cache so the next ``get_settings()`` re-reads the database."""
    global _cache
    _cache = None
