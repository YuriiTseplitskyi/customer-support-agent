"""Builds the application for the API and the UI, with an LLM or with the scripted stand-in."""

from __future__ import annotations

import os

from agents.analysis_agent.config import AnalysisAgentSettings
from agents.analysis_agent.service import AnalysisAgentService
from agents.support_agent.config import SupportAgentSettings
from agents.support_agent.service import SupportAgentService

from .config import AppSettings
from .errors import LLMError
from .orchestrator import AppOrchestrator
from .store import ConversationStore


def llm_key_is_set() -> bool:
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


def _require_llm_key() -> None:
    if not llm_key_is_set():
        raise LLMError(
            "llm_key_missing",
            "OPENAI_API_KEY is not set. Set it, or use SUPPORT_AGENT_MODE=scripted to run "
            "without an LLM.",
        )


def build_orchestrator(
    settings: AppSettings | None = None, store: ConversationStore | None = None
) -> AppOrchestrator:
    settings = settings or AppSettings.from_env()
    support_settings = SupportAgentSettings.from_env()
    analysis_settings = AnalysisAgentSettings.from_env()

    if settings.mode == "scripted":
        from demo.offline_model import OfflineChatModel

        analysis_settings.llm_classification_enabled = False

        def support_service() -> SupportAgentService:
            return SupportAgentService.from_env(support_settings, model=OfflineChatModel())

        def analysis_service() -> AnalysisAgentService:
            return AnalysisAgentService.from_env(analysis_settings)

    else:

        def support_service() -> SupportAgentService:
            _require_llm_key()
            return SupportAgentService.from_env(support_settings)

        def analysis_service() -> AnalysisAgentService:
            if analysis_settings.llm_classification_enabled:
                _require_llm_key()
            return AnalysisAgentService.from_env(analysis_settings)

    return AppOrchestrator(
        store or ConversationStore(),
        support_service_factory=support_service,
        analysis_service_factory=analysis_service,
        max_message_chars=settings.max_message_chars,
        max_dialogue_messages=settings.max_dialogue_messages,
    )
