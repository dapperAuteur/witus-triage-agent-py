"""Environment access for the Python port.

Port of the agent-relevant part of ``lib/env.ts``. Same design: lenient by
default. Every variable is optional, so reading the environment never fails
just because a key is unset. Code that truly needs a value calls
``require_env``, which raises a clear, named error at the point of use.

Differences from the TypeScript module:

* Values are read from ``os.environ`` on every call instead of being parsed
  and cached once. That keeps tests simple (monkeypatch the env and go).
* Only the variables the agent core reads are listed. The Next.js app's auth,
  tracing, and webhook variables stay in the TypeScript repo.
* ``.env`` loading happens in the CLI and parity entry points only
  (``load_dotenv_file``), never at import time.
"""

from __future__ import annotations

import os
from pathlib import Path

# The variable names below match the TypeScript agent and the SDK port, so a
# value can be copied between repos unchanged.
KNOWN_VARS: tuple[str, ...] = (
    # Pooled Postgres connection, used by the read-only tools.
    "STORAGE_DATABASE_URL",
    # Direct/unpooled connection, used by the checkpointer (it runs DDL).
    "STORAGE_DATABASE_URL_UNPOOLED",
    # LLM providers.
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "CEREBRAS_API_KEY",
    "OPENROUTER_API_KEY",
    "MISTRAL_API_KEY",
    "TOGETHER_API_KEY",
    "OLLAMA_BASE_URL",
    "TRIAGE_LLM_PROVIDER",
    "TRIAGE_FALLBACK_PROVIDERS",
    # Execution gate (from the SDK port): mutating tools are dry runs unless
    # this is exactly "true".
    "TRIAGE_EXECUTE",
    # Mobile Text Alerts, used by escalate_sms only when TRIAGE_EXECUTE=true.
    "MOBILE_TEXT_ALERTS_API_KEY",
    "MOBILE_TEXT_ALERTS_RECIPIENTS",
)


class MissingEnvError(RuntimeError):
    """A variable the calling code cannot work without is unset."""


def optional_env(name: str) -> str | None:
    """Read an optional variable. Empty strings count as unset."""
    value = os.environ.get(name)
    return value if value else None


def require_env(name: str) -> str:
    """Read a required variable or raise a clear, named error."""
    value = optional_env(name)
    if value is None:
        raise MissingEnvError(
            f"Missing required environment variable: {name}. "
            "Copy .env.example to .env and fill it in."
        )
    return value


def execute_enabled() -> bool:
    """Execution gate for the mutating tools (tag_and_file, escalate_sms).

    Default False: an approved execution is logged as a dry run. Nothing
    writes to the triage database and no SMS is sent. This matches the SDK
    port, which points at the same database the production agent owns, so
    mutations stay off unless BAM opts in with ``TRIAGE_EXECUTE=true``.
    """
    return optional_env("TRIAGE_EXECUTE") == "true"


def load_dotenv_file(path: Path | None = None) -> None:
    """Load ``.env`` from the working directory (or ``path``) without overriding.

    Called by the CLI and parity script only. Variables already set in the
    process environment win over the file.
    """
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=path or Path.cwd() / ".env", override=False)
