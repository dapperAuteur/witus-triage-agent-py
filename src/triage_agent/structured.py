"""One helper for the three structured-output LLM calls (classify, propose, draft_reply).

Each caller builds its runnable with
``with_fallback.build_structured_model_with_fallback`` and hands it here.

LangChain JS takes the function name as an option:
``withStructuredOutput(schema, { name: "classify_submission" })``. LangChain
Python takes the name from the schema's title, so each LLM-facing schema in
this port sets ``model_config = ConfigDict(title=...)`` to the same name.

The structured-output *method* is left at each provider's default. Those
defaults were checked against the installed packages on both sides and they
match: Anthropic and Mistral use tool calling, while Google, Ollama, and
ChatOpenAI (Cerebras, OpenRouter, Together) use a JSON schema.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.runnables import Runnable
from pydantic import BaseModel


def invoke_structured[T: BaseModel](
    runnable: Runnable[LanguageModelInput, Any],
    result_type: type[T],
    messages: Sequence[tuple[str, str]],
) -> T:
    """Call a structured-output ``runnable`` and return its answer as ``result_type``.

    The provider may hand back a model instance or a plain dict. Either way
    the result is validated into ``result_type``, so bad output raises here
    (and the calling node's fail-soft path catches it).
    """
    raw: Any = runnable.invoke(list(messages))
    data = raw.model_dump() if isinstance(raw, BaseModel) else raw
    return result_type.model_validate(data)
