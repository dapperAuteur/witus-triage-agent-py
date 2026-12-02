"""Pure model configuration: provider and node names, the default model matrix.

Port of ``agent/model-config.ts``. No imports beyond typing, on purpose, the
same as the TypeScript file.

Provider cost classes:

* "free": Ollama (local) or a hosted free tier (Cerebras, OpenRouter,
  Mistral, Together). Rate-limited, $0 in the normal case.
* "paid": Anthropic and Google. Per-token billing. Used as the emergency
  fallback or for quality-sensitive runs.

The model ids below are copied from the TypeScript file as they stand. They
are configuration owned by the providers, not facts this port checks. The SDK
port recorded on 2026-08-05 that the Cerebras id returned MODEL_NOT_FOUND.
"""

from __future__ import annotations

from typing import Literal

# Default Anthropic model.
ANTHROPIC_MODEL = "claude-sonnet-4-6"
# Default Google model.
GOOGLE_MODEL = "gemini-2.5-flash"
# Default Ollama model, small enough for a laptop.
OLLAMA_MODEL = "llama3.1:8b"
# Default Cerebras model.
CEREBRAS_MODEL = "llama-3.3-70b"
# Default OpenRouter model, the `:free` tier.
OPENROUTER_MODEL = "deepseek/deepseek-chat:free"
# Default Mistral model.
MISTRAL_MODEL = "mistral-small-latest"
# Default Together model, the free Turbo tier.
TOGETHER_MODEL = "meta-llama/Llama-3.3-70B-Instruct-Turbo-Free"

TriageLlmProvider = Literal[
    "ollama",
    "cerebras",
    "openrouter",
    "mistral",
    "together",
    "anthropic",
    "google",
]

# Display order: free providers first, then paid.
TRIAGE_PROVIDERS: tuple[TriageLlmProvider, ...] = (
    "ollama",
    "cerebras",
    "openrouter",
    "mistral",
    "together",
    "anthropic",
    "google",
)

ProviderCostClass = Literal["free", "paid"]

PROVIDER_COST_CLASS: dict[TriageLlmProvider, ProviderCostClass] = {
    "ollama": "free",
    "cerebras": "free",
    "openrouter": "free",
    "mistral": "free",
    "together": "free",
    "anthropic": "paid",
    "google": "paid",
}

PROVIDER_LABELS: dict[TriageLlmProvider, str] = {
    "ollama": "Ollama (local)",
    "cerebras": "Cerebras",
    "openrouter": "OpenRouter",
    "mistral": "Mistral",
    "together": "Together AI",
    "anthropic": "Anthropic Claude",
    "google": "Google Gemini",
}

# The graph nodes that make an LLM call (`draft_reply` is the draft_reply tool).
TriageNode = Literal["classify", "propose", "draft_reply"]

TRIAGE_NODES: tuple[TriageNode, ...] = ("classify", "propose", "draft_reply")


def _same_for_every_node(model: str) -> dict[TriageNode, str]:
    return {"classify": model, "propose": model, "draft_reply": model}


# Built-in model matrix: the fallback when `app_settings` has no row or a
# node's slot is blank.
DEFAULT_MODELS: dict[TriageLlmProvider, dict[TriageNode, str]] = {
    "anthropic": _same_for_every_node(ANTHROPIC_MODEL),
    "google": _same_for_every_node(GOOGLE_MODEL),
    "ollama": _same_for_every_node(OLLAMA_MODEL),
    "cerebras": _same_for_every_node(CEREBRAS_MODEL),
    "openrouter": _same_for_every_node(OPENROUTER_MODEL),
    "mistral": _same_for_every_node(MISTRAL_MODEL),
    "together": _same_for_every_node(TOGETHER_MODEL),
}

# The environment variable that holds each provider's API key. Ollama is local
# and needs none. (In the TypeScript agent this mapping lives inline in the
# switch statement in model.ts.)
PROVIDER_API_KEY_ENV: dict[TriageLlmProvider, str | None] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GEMINI_API_KEY",
    "ollama": None,
    "cerebras": "CEREBRAS_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "together": "TOGETHER_API_KEY",
}


def is_provider(value: str) -> bool:
    return value in TRIAGE_PROVIDERS
