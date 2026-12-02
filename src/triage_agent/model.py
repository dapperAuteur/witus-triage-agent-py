"""Chat-model factory for the triage agent.

Port of ``agent/model.ts``. The agent runs on seven providers: Anthropic and
Google as paid options, plus Ollama (local) and four hosted free tiers
(Cerebras, OpenRouter, Mistral, Together). The model id is picked per graph
node. Which provider and which model each node uses comes from the runtime
settings (see ``settings.py``).

Provider resolution, highest precedence first:

1. ``TRIAGE_LLM_PROVIDER`` env var, a hard override.
2. The stored ``app_settings.provider``.
3. A default from whichever API key is present.

Python LangChain classes used (one per TypeScript class):

    @langchain/anthropic     ChatAnthropic          -> langchain_anthropic.ChatAnthropic
    @langchain/google-genai  ChatGoogleGenerativeAI -> langchain_google_genai.ChatGoogleGenerativeAI
    @langchain/ollama        ChatOllama             -> langchain_ollama.ChatOllama
    @langchain/mistralai     ChatMistralAI          -> langchain_mistralai.ChatMistralAI
    @langchain/openai        ChatOpenAI             -> langchain_openai.ChatOpenAI
                             (Cerebras, OpenRouter, Together via their
                             OpenAI-compatible endpoints)

Each provider class is imported inside its branch, so building one provider
never imports the other six SDKs.
"""

from __future__ import annotations

from typing import cast

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import SecretStr

from triage_agent.env import optional_env, require_env
from triage_agent.model_config import (
    DEFAULT_MODELS,
    PROVIDER_API_KEY_ENV,
    TRIAGE_PROVIDERS,
    TriageLlmProvider,
    TriageNode,
    is_provider,
)
from triage_agent.settings import get_settings

# OpenAI-compatible endpoints, per provider.
OPENAI_COMPATIBLE_BASE_URLS: dict[str, str] = {
    "cerebras": "https://api.cerebras.ai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "together": "https://api.together.xyz/v1",
}

# Bounded retries. Two keeps worst-case latency sane; nodes are fail-soft, so
# real exhaustion degrades gracefully rather than hanging the graph.
MAX_RETRIES = 2

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


class ProviderConfigError(RuntimeError):
    """No usable provider, or an invalid TRIAGE_LLM_PROVIDER value."""


def resolve_provider() -> TriageLlmProvider:
    """Resolve the provider from the environment only.

    The ``TRIAGE_LLM_PROVIDER`` override, else whichever paid API key is
    present. Callers that need the stored provider go through
    ``get_settings()``.
    """
    explicit = optional_env("TRIAGE_LLM_PROVIDER")
    if explicit and is_provider(explicit):
        return cast(TriageLlmProvider, explicit)
    if explicit:
        raise ProviderConfigError(
            f'TRIAGE_LLM_PROVIDER must be one of {", ".join(TRIAGE_PROVIDERS)} (got "{explicit}").'
        )
    if optional_env("ANTHROPIC_API_KEY"):
        return "anthropic"
    if optional_env("GEMINI_API_KEY"):
        return "google"
    raise ProviderConfigError(
        "No LLM provider configured. Set TRIAGE_LLM_PROVIDER (e.g. ollama, "
        "cerebras, anthropic, google) or supply an ANTHROPIC_API_KEY / "
        "GEMINI_API_KEY."
    )


def build_chat_model(
    node: TriageNode,
    *,
    provider: TriageLlmProvider | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> BaseChatModel:
    """Build the chat model for a node from the active runtime settings.

    ``provider`` overrides the settings-stored provider for this call (used
    by the fallback chain). ``temperature`` and ``max_tokens`` override the
    settings-level defaults.
    """
    settings = get_settings()
    chosen: TriageLlmProvider = provider or settings.provider
    model = settings.models.get(chosen, {}).get(node) or DEFAULT_MODELS[chosen][node]
    temp = temperature if temperature is not None else settings.temperature
    tokens = max_tokens if max_tokens is not None else settings.max_tokens

    if chosen == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model,
            temperature=temp,
            max_tokens=tokens,
            max_retries=MAX_RETRIES,
            api_key=SecretStr(require_env("ANTHROPIC_API_KEY")),
            timeout=None,
            stop=None,
        )

    if chosen == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model,
            temperature=temp,
            max_output_tokens=tokens,
            max_retries=MAX_RETRIES,
            google_api_key=SecretStr(require_env("GEMINI_API_KEY")),
        )

    if chosen == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model,
            temperature=temp,
            num_predict=tokens,
            base_url=optional_env("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL,
        )

    if chosen == "mistral":
        from langchain_mistralai import ChatMistralAI

        return ChatMistralAI(
            model=model,
            temperature=temp,
            max_tokens=tokens,
            max_retries=MAX_RETRIES,
            api_key=SecretStr(require_env("MISTRAL_API_KEY")),
        )

    if chosen in ("cerebras", "openrouter", "together"):
        from langchain_openai import ChatOpenAI

        key_env = PROVIDER_API_KEY_ENV[chosen]
        assert key_env is not None
        return ChatOpenAI(
            model=model,
            temperature=temp,
            # LangChain JS sends `max_tokens` for these models; LangChain
            # Python would send `max_completion_tokens`, which not every
            # OpenAI-compatible host accepts. extra_body keeps the request
            # field the same as the TypeScript agent's.
            extra_body={"max_tokens": tokens},
            max_retries=MAX_RETRIES,
            api_key=SecretStr(require_env(key_env)),
            base_url=OPENAI_COMPATIBLE_BASE_URLS[chosen],
        )

    raise ProviderConfigError(f"Unhandled provider: {chosen}")


def active_model_id() -> str:
    """The model id the classify node will use under the current settings."""
    settings = get_settings()
    return (
        settings.models.get(settings.provider, {}).get("classify")
        or DEFAULT_MODELS[settings.provider]["classify"]
    )
