"""Builds the application for the API and the UI, with an LLM or with the scripted stand-in."""

from __future__ import annotations

import os
import sqlite3

import yaml

from agents.analysis_agent.config import AnalysisAgentSettings
from agents.analysis_agent.service import AnalysisAgentService
from agents.support_agent.config import SupportAgentSettings
from agents.support_agent.service import SupportAgentService

from .config import AppSettings
from .orchestrator import AppOrchestrator
from .store import ConversationStore


def llm_key_is_set() -> bool:
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


def build_orchestrator(
    settings: AppSettings | None = None, store: ConversationStore | None = None
) -> AppOrchestrator:
    """Raises ValueError if a setting or a file it names is wrong."""
    settings = settings or AppSettings.from_env()
    support_settings = SupportAgentSettings.from_env()
    analysis_settings = AnalysisAgentSettings.from_env()
    model = None
    if settings.mode == "scripted":
        from demo.offline_model import OfflineChatModel

        model = OfflineChatModel()
        analysis_settings.llm_classification_enabled = False

    def support_service() -> SupportAgentService:
        return SupportAgentService.from_env(support_settings, model=model)

    def analysis_service() -> AnalysisAgentService:
        return AnalysisAgentService.from_env(analysis_settings)

    # Open both agents once, so a missing file stops the start and not the first customer.
    for name, service in (("SUPPORT_AGENT", support_service), ("ANALYSIS_AGENT", analysis_service)):
        try:
            with service():
                pass
        except (OSError, sqlite3.Error, yaml.YAMLError) as error:
            raise ValueError(f"a file of the {name}_* settings cannot be used: {error}") from error

    return AppOrchestrator(
        store or ConversationStore(),
        support_service_factory=support_service,
        analysis_service_factory=analysis_service,
        max_message_chars=settings.max_message_chars,
        max_dialogue_messages=settings.max_dialogue_messages,
    )
