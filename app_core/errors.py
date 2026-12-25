from __future__ import annotations

import openai
from langgraph.errors import GraphRecursionError

from agents.support_agent.contracts import AgentReplyError, MissingKeyError, TurnTimeoutError


class AppError(RuntimeError):
    """An expected failure. Its text can be shown: no key, no text of the LLM provider."""

    code = "app_error"


class ConversationNotFoundError(AppError):
    code = "conversation_not_found"


class ConversationPausedError(AppError):
    """The conversation waits for a support worker."""

    code = "conversation_paused"


class ConversationBusyError(AppError):
    code = "conversation_busy"


class ConversationTooLongError(AppError):
    code = "conversation_too_long"


class MessageTooLongError(AppError):
    code = "message_too_long"


class ConversationChangedError(AppError):
    code = "conversation_changed"


class NotWaitingError(AppError):
    code = "not_waiting"


class InvalidNameError(AppError):
    code = "invalid_name"


class NoDraftError(AppError):
    code = "no_draft"


class LLMError(AppError):
    """The model could not produce a reply."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


_LLM_ERRORS: list[tuple[type[Exception], str, str]] = [
    (
        MissingKeyError,
        "llm_key_missing",
        "OPENAI_API_KEY is not set. Set it, or use SUPPORT_AGENT_MODE=scripted to go without.",
    ),
    # The first match wins: a timeout is also a connection error, and all are OpenAIError.
    (openai.AuthenticationError, "llm_key_rejected", "The LLM provider rejected the API key."),
    (
        openai.PermissionDeniedError,
        "llm_key_rejected",
        "The API key has no access to the configured model.",
    ),
    (
        openai.RateLimitError,
        "llm_rate_limited",
        "The LLM provider refused the call: rate limit reached or no credit left.",
    ),
    (openai.NotFoundError, "llm_model_not_found", "The LLM provider has no such model."),
    (openai.APITimeoutError, "llm_timeout", "The LLM provider did not answer in time."),
    (TurnTimeoutError, "llm_timeout", "The agent did not finish the reply in time."),
    (openai.APIConnectionError, "llm_unreachable", "The LLM provider cannot be reached."),
    (openai.OpenAIError, "llm_failed", "The LLM provider returned an error."),
    (GraphRecursionError, "llm_failed", "The agent made too many lookups without an answer."),
    (AgentReplyError, "llm_failed", "The model gave no complete reply."),
]


def as_llm_error(error: Exception) -> LLMError | None:
    for error_type, code, message in _LLM_ERRORS:
        if isinstance(error, error_type):
            return LLMError(code, message)
    return None
