"""The seven-provider factory and the fallback chain. Nothing here calls a provider."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables.fallbacks import RunnableWithFallbacks
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mistralai import ChatMistralAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from tests.fakes import FakeStructuredChatModel, classification_answer
from triage_agent import with_fallback
from triage_agent.fail_soft import failed_soft_nodes
from triage_agent.model import (
    OPENAI_COMPATIBLE_BASE_URLS,
    ProviderConfigError,
    build_chat_model,
    resolve_provider,
)
from triage_agent.model_config import (
    DEFAULT_MODELS,
    PROVIDER_API_KEY_ENV,
    TRIAGE_PROVIDERS,
    TriageLlmProvider,
)
from triage_agent.nodes.classify import ClassifySubmissionOutput, classify
from triage_agent.schemas import Classification, RawSubmission
from triage_agent.structured import invoke_structured

EXPECTED_CLASS: dict[str, type[BaseChatModel]] = {
    "anthropic": ChatAnthropic,
    "google": ChatGoogleGenerativeAI,
    "ollama": ChatOllama,
    "mistral": ChatMistralAI,
    "cerebras": ChatOpenAI,
    "openrouter": ChatOpenAI,
    "together": ChatOpenAI,
}


def model_id(model: BaseChatModel) -> str:
    for attr in ("model", "model_name"):
        value = getattr(model, attr, None)
        if isinstance(value, str):
            return value
    raise AssertionError(f"no model id on {model!r}")


def test_provider_list_matches_typescript() -> None:
    assert TRIAGE_PROVIDERS == (
        "ollama",
        "cerebras",
        "openrouter",
        "mistral",
        "together",
        "anthropic",
        "google",
    )
    assert DEFAULT_MODELS["anthropic"]["classify"] == "claude-sonnet-4-6"
    assert DEFAULT_MODELS["google"]["propose"] == "gemini-2.5-flash"
    assert DEFAULT_MODELS["mistral"]["draft_reply"] == "mistral-small-latest"


@pytest.mark.parametrize("provider", TRIAGE_PROVIDERS)
def test_dispatch_builds_the_right_class_with_the_default_model(
    monkeypatch: pytest.MonkeyPatch, provider: TriageLlmProvider
) -> None:
    key_env = PROVIDER_API_KEY_ENV[provider]
    if key_env:
        monkeypatch.setenv(key_env, f"test-{provider}")
    monkeypatch.setenv("TRIAGE_LLM_PROVIDER", provider)
    model = build_chat_model("classify", temperature=0)
    assert isinstance(model, EXPECTED_CLASS[provider])
    assert model_id(model) == DEFAULT_MODELS[provider]["classify"]


@pytest.mark.parametrize("provider", ["cerebras", "openrouter", "together"])
def test_openai_compatible_endpoints_and_max_tokens_field(
    monkeypatch: pytest.MonkeyPatch, provider: TriageLlmProvider
) -> None:
    key_env = PROVIDER_API_KEY_ENV[provider]
    assert key_env
    monkeypatch.setenv(key_env, "k")
    model = build_chat_model("propose", provider=provider, max_tokens=321)
    assert isinstance(model, ChatOpenAI)
    assert model.openai_api_base == OPENAI_COMPATIBLE_BASE_URLS[provider]
    # Same request field LangChain JS sends: max_tokens, not max_completion_tokens.
    assert model.extra_body == {"max_tokens": 321}
    assert model.max_tokens is None


def test_ollama_base_url_default_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    model = build_chat_model("classify", provider="ollama")
    assert isinstance(model, ChatOllama)
    assert model.base_url == "http://localhost:11434"
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.local:1234")
    model = build_chat_model("classify", provider="ollama")
    assert isinstance(model, ChatOllama)
    assert model.base_url == "http://ollama.local:1234"


def test_temperature_and_tokens_flow_through(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    model = build_chat_model("draft_reply", temperature=0.3, max_tokens=99)
    assert isinstance(model, ChatAnthropic)
    assert model.temperature == 0.3
    assert model.max_tokens == 99
    assert model.max_retries == 2


@pytest.mark.parametrize(
    "provider", [p for p in TRIAGE_PROVIDERS if PROVIDER_API_KEY_ENV[p] is not None]
)
def test_missing_key_is_a_clear_error(provider: TriageLlmProvider) -> None:
    with pytest.raises(Exception, match=str(PROVIDER_API_KEY_ENV[provider])):
        build_chat_model("classify", provider=provider)


def test_no_key_default_provider_is_google_like_typescript() -> None:
    # settings.keys_default_provider: anthropic if its key is set, else google.
    with pytest.raises(Exception, match="GEMINI_API_KEY"):
        build_chat_model("classify")


def test_resolve_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ProviderConfigError, match="No LLM provider configured"):
        resolve_provider()
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    assert resolve_provider() == "google"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    assert resolve_provider() == "anthropic"
    monkeypatch.setenv("TRIAGE_LLM_PROVIDER", "ollama")
    assert resolve_provider() == "ollama"
    monkeypatch.setenv("TRIAGE_LLM_PROVIDER", "openai")
    with pytest.raises(ProviderConfigError, match='got "openai"'):
        resolve_provider()


def test_parse_fallback_providers(caplog: pytest.LogCaptureFixture) -> None:
    parse = with_fallback.parse_fallback_providers
    assert parse(None) == []
    assert parse("") == []
    assert parse(" OpenRouter , anthropic,,bogus ") == ["openrouter", "anthropic"]
    assert any("bogus" in r.getMessage() for r in caplog.records)


def test_no_chain_is_the_structured_primary(monkeypatch: pytest.MonkeyPatch) -> None:
    primary = FakeStructuredChatModel(
        label="primary", answers={"classify_submission": classification_answer("bug_report")}
    )
    monkeypatch.setattr(with_fallback, "build_chat_model", lambda node, **kw: primary)
    model = with_fallback.build_structured_model_with_fallback("classify", ClassifySubmissionOutput)
    assert not isinstance(model, RunnableWithFallbacks)
    result = invoke_structured(model, Classification, [("human", "hello")])
    assert result.category == "bug_report"
    assert primary.titles_called() == ["classify_submission"]


def two_providers(
    monkeypatch: pytest.MonkeyPatch,
    primary: FakeStructuredChatModel,
    backup: FakeStructuredChatModel,
) -> list[tuple[str, str | None]]:
    built: list[tuple[str, str | None]] = []

    def fake_build(node: str, *, provider: str | None = None, **kw: Any) -> BaseChatModel:
        built.append((node, provider))
        return backup if provider == "anthropic" else primary

    monkeypatch.setattr(with_fallback, "build_chat_model", fake_build)
    monkeypatch.setenv("TRIAGE_FALLBACK_PROVIDERS", "anthropic")
    return built


@pytest.mark.parametrize(
    "primary_answer",
    [RuntimeError("429 quota"), {"category": "not a category"}],
    ids=["primary raises", "primary output does not parse"],
)
def test_fallback_chain_keeps_structured_output(
    monkeypatch: pytest.MonkeyPatch, primary_answer: Any
) -> None:
    """Guardrail gap W2: structured output first, then the chain.

    The primary fails (an error, or output that does not fit the schema) and
    the fallback's parsed answer comes back.
    """
    primary = FakeStructuredChatModel(
        label="primary", answers={"classify_submission": primary_answer}
    )
    backup = FakeStructuredChatModel(
        label="backup", answers={"classify_submission": classification_answer("bug_report")}
    )
    built = two_providers(monkeypatch, primary, backup)

    model = with_fallback.build_structured_model_with_fallback(
        "classify", ClassifySubmissionOutput, temperature=0
    )
    assert isinstance(model, RunnableWithFallbacks)
    assert built == [("classify", None), ("classify", "anthropic")]

    result = invoke_structured(model, Classification, [("human", "hello")])
    assert result.category == "bug_report"
    assert primary.titles_called() == ["classify_submission"]
    assert backup.titles_called() == ["classify_submission"]


def test_fallback_is_not_called_when_the_primary_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    primary = FakeStructuredChatModel(
        label="primary", answers={"classify_submission": classification_answer("billing_issue")}
    )
    backup = FakeStructuredChatModel(
        label="backup", answers={"classify_submission": classification_answer("spam")}
    )
    two_providers(monkeypatch, primary, backup)
    model = with_fallback.build_structured_model_with_fallback("classify", ClassifySubmissionOutput)
    result = invoke_structured(model, Classification, [("human", "hello")])
    assert result.category == "billing_issue"
    assert backup.titles_called() == []


def test_classify_gets_a_real_classification_through_the_chain(
    monkeypatch: pytest.MonkeyPatch, raw: RawSubmission
) -> None:
    primary = FakeStructuredChatModel(
        label="primary", answers={"classify_submission": RuntimeError("rate limited")}
    )
    backup = FakeStructuredChatModel(
        label="backup", answers={"classify_submission": classification_answer("billing_issue")}
    )
    two_providers(monkeypatch, primary, backup)
    classification = classify({"raw_submission": raw})["classification"]
    assert classification is not None
    assert classification.category == "billing_issue"
    assert failed_soft_nodes(classification=classification) == []


def test_fallback_build_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    # A fallback whose key is missing fails the build, as Promise.all does in
    # TypeScript; the calling node's fail-soft path then catches it.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("TRIAGE_FALLBACK_PROVIDERS", "mistral")
    with pytest.raises(Exception, match="MISTRAL_API_KEY"):
        with_fallback.build_structured_model_with_fallback("classify", ClassifySubmissionOutput)
