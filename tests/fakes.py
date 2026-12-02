"""A scripted chat model for offline tests. No network, no keys.

LangChain's own fake chat models do not support ``with_structured_output``,
which every LLM call in this agent uses. ``FakeStructuredChatModel`` does:
it answers each structured-output call from a script keyed by the schema's
title (``classify_submission``, ``propose_action``, ``draft_reply``) and
records the messages it was sent, so tests can check the prompts too.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, ConfigDict, Field

Answer = dict[str, Any] | Exception | Callable[[list[BaseMessage]], dict[str, Any]]


class Call(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    schema_title: str
    messages: list[BaseMessage]


class FakeStructuredChatModel(BaseChatModel):
    """Returns scripted structured outputs. Raises scripted exceptions."""

    answers: dict[str, Answer] = Field(default_factory=dict)
    calls: list[Call] = Field(default_factory=list)
    label: str = "fake"

    @property
    def _llm_type(self) -> str:
        return "fake-structured"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("Only with_structured_output is scripted.")

    def with_structured_output(  # type: ignore[override]
        self, schema: type[BaseModel], **kwargs: Any
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        title = str(schema.model_json_schema().get("title", schema.__name__))

        def respond(value: LanguageModelInput) -> dict[str, Any] | BaseModel:
            messages = self._to_messages(value)
            self.calls.append(Call(schema_title=title, messages=messages))
            answer = self.answers.get(title)
            if answer is None:
                raise LookupError(f"{self.label}: no scripted answer for {title!r}")
            if isinstance(answer, Exception):
                raise answer
            data = answer(messages) if callable(answer) else answer
            return schema.model_validate(data)

        return RunnableLambda(respond)

    @staticmethod
    def _to_messages(value: LanguageModelInput) -> list[BaseMessage]:
        from langchain_core.messages import convert_to_messages

        if isinstance(value, PromptValue):
            return value.to_messages()
        if isinstance(value, str):
            return list(convert_to_messages([("human", value)]))
        return list(convert_to_messages(value))

    def titles_called(self) -> list[str]:
        return [c.schema_title for c in self.calls]


def classification_answer(
    category: str = "support_question", confidence: float = 0.92
) -> dict[str, Any]:
    return {
        "category": category,
        "confidence": confidence,
        "rationale": "The sender asks how to use a feature; nothing is broken.",
    }


def scripted_model(
    category: str = "support_question",
    action: str = "draft_for_human",
    draft: str = "Hi Rosa, here is how streaks work. The WitUS team",
) -> FakeStructuredChatModel:
    return FakeStructuredChatModel(
        answers={
            "classify_submission": classification_answer(category),
            "propose_action": {"type": action, "reasoning": "Scripted reasoning."},
            "draft_reply": {"draft": draft, "citations": []},
        }
    )
