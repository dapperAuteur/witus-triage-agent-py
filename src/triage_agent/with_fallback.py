"""Build a structured-output model for a node, with a provider-fallback chain.

Port of ``agent/with-fallback.ts``. When ``TRIAGE_FALLBACK_PROVIDERS`` is set
(comma-separated provider names, e.g. ``openrouter,anthropic``), the primary
model gets a fallback chain: if it raises (rate limit, 5xx, quota,
unparseable output), each fallback is tried in order.

Order matters, and it now matches the TypeScript agent (guardrail gap W2,
fixed there on 2026-12-04). Structured output is applied to the primary and
to every fallback first, and then the structured runnables are chained. In
LangChain JS the old order (chain first, then ``withStructuredOutput``)
failed on every call, because ``RunnableWithFallbacks`` there has no
``withStructuredOutput``. In LangChain Python the old order happened to
work, since ``RunnableWithFallbacks`` forwards ``with_structured_output``,
but this port follows the TypeScript shape so both read the same.
``tests/test_model.py`` checks it with fake models.

Every node calls ``with_fallback.build_structured_model_with_fallback``
through this module, and that function calls ``build_chat_model`` through
this module too, so tests can swap the model in one place.
"""

from __future__ import annotations

import logging
from typing import Any, cast

from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel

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


def build_structured_model_with_fallback(
    node: TriageNode,
    llm_schema: type[BaseModel],
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> Runnable[LanguageModelInput, Any]:
    """The structured-output runnable for ``node``.

    ``llm_schema`` is the schema the model sees; its title is the function
    name (see ``structured.py``). With no chain configured this is
    ``primary.with_structured_output(llm_schema)``. With a chain, each
    provider's model gets ``with_structured_output`` first and the results
    are chained, so the output stays parsed whichever provider answers.
    """

    def structured(model: BaseChatModel) -> Runnable[LanguageModelInput, Any]:
        return model.with_structured_output(llm_schema)

    primary = structured(build_chat_model(node, temperature=temperature, max_tokens=max_tokens))
    chain = parse_fallback_providers(optional_env("TRIAGE_FALLBACK_PROVIDERS"))
    if not chain:
        return primary
    fallbacks = [
        structured(
            build_chat_model(node, provider=p, temperature=temperature, max_tokens=max_tokens)
        )
        for p in chain
    ]
    return primary.with_fallbacks(fallbacks)
