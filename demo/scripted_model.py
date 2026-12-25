"""A stand-in for the LLM: it plays prepared steps instead of calling a model."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agents.analysis_agent.config import AnalysisAgentSettings
from agents.analysis_agent.service import AnalysisAgentService
from agents.support_agent.config import SupportAgentSettings
from agents.support_agent.service import SupportAgentService
from app_core.orchestrator import AppOrchestrator
from app_core.store import ConversationStore


@dataclass(frozen=True)
class CallTool:
    """The model asks for a tool; the real tool runs."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Say:
    """The model answers. A callable gets the tool results of the turn and returns the text."""

    text: str | Callable[[list[dict[str, Any]]], str]


class ScriptedChatModel(BaseChatModel):
    script: list[Any]
    prompts: list[Any] = []
    tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-stand-in"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChatModel:
        self.tool_names = [tool.name for tool in tools]
        return self

    def _next_step(self, messages: list[BaseMessage]) -> CallTool | Say:
        if not self.script:
            raise RuntimeError("The script has no step left for this call.")
        return self.script.pop(0)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.prompts.append(list(messages))
        step = self._next_step(messages)
        if isinstance(step, CallTool):
            if step.name not in self.tool_names:
                raise ValueError(f"The agent has no tool named {step.name}.")
            call = {"name": step.name, "args": step.args, "id": f"call-{len(self.prompts)}"}
            message = AIMessage(content="", tool_calls=[call])
        else:
            results = [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]
            text = step.text(results) if callable(step.text) else step.text
            message = AIMessage(content=text)
        return ChatResult(generations=[ChatGeneration(message=message)])


def build_scripted_desk(
    model: ScriptedChatModel, *, conversations_dir: Path, checkpoints_dir: Path
) -> AppOrchestrator:
    """The real orchestrator, store, agents and rules; only the model is replaced."""
    support_settings = SupportAgentSettings(
        checkpoint_path=checkpoints_dir / "support_agent.sqlite"
    )
    analysis_settings = AnalysisAgentSettings(
        checkpoint_path=checkpoints_dir / "analysis_agent.sqlite",
        llm_classification_enabled=False,
    )
    return AppOrchestrator(
        ConversationStore(conversations_dir),
        support_service_factory=lambda: SupportAgentService.from_env(support_settings, model=model),
        analysis_service_factory=lambda: AnalysisAgentService.from_env(analysis_settings),
    )
