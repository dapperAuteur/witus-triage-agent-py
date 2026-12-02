"""Build a chat model for a node, with a provider-fallback chain.

Port of ``agent/with-fallback.ts``. When ``TRIAGE_FALLBACK_PROVIDERS`` is set
(comma-separated provider names, e.g. ``openrouter,anthropic``), the primary
model is wrapped with LangChain's ``with_fallbacks([...])``. If the primary
raises (rate limit, 5xx, quota), each fallback is tried in order.

One behavior differs from the TypeScript agent, and it is a fix, not a
choice made here. In LangChain JS, ``withFallbacks()`` returns a Runnable with
no ``withStructuredOutput`` method, so with the env var set every classify
and propose call throws and fail-softs (the SDK port found and reported this
on 2026-08-05). In LangChain Python, ``RunnableWithFallbacks`` forwards
``with_structured_output`` to the primary and to every fallback, so the same
code shape works. ``tests/test_model.py`` proves it with fake models.

Every node calls ``with_fallback.build_chat_model_with_fallback`` through this
module (not a copied name), so tests can swap the model in one place.
"""

from __future__ import annotations

import logging
from typing import cast

from langchain_core.language_models.chat_models import BaseChatModel

from triage_agent.env import optional_env
from triage_agent.model import build_chat_model
from triage_agent.model_config import TriageLlmProvider, TriageNode, is_provider

logger = logging.getLogger("triage")


def parse_fallback_providers(raw: str | None) -> list[TriageLlmProvider]:
    """Parse ``TRIAGE_FALLBACK_PROVIDERS`` into provider names.

    Unknown entries are dropped with a warning, so a stale env value never
    blocks the primary call.
    """
    if not raw:
        return []
    out: list[TriageLlmProvider] = []
    for part in raw.split(","):
        name = part.strip().lower()
        if not name:
            continue
        if not is_provider(name):
            logger.warning(
                '[triage] TRIAGE_FALLBACK_PROVIDERS: dropping unknown provider "%s"', name
            )
            continue
        out.append(cast(TriageLlmProvider, name))
    return out


def build_chat_model_with_fallback(
    node: TriageNode,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> BaseChatModel:
    """The model for ``node``, wrapped in a fallback chain when one is configured.

    With no chain configured this returns the bare primary unchanged. With a
    chain it returns a ``RunnableWithFallbacks``, cast to ``BaseChatModel``
    the same way the TypeScript code casts it, because callers only use
    ``with_structured_output`` (which the wrapper forwards).
    """
    primary = build_chat_model(node, temperature=temperature, max_tokens=max_tokens)
    chain = parse_fallback_providers(optional_env("TRIAGE_FALLBACK_PROVIDERS"))
    if not chain:
        return primary
    fallbacks = [
        build_chat_model(node, provider=p, temperature=temperature, max_tokens=max_tokens)
        for p in chain
    ]
    return cast(BaseChatModel, primary.with_fallbacks(fallbacks))
