from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

from agents.shared import load_project_env, optional_env

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class SupportAgentSettings(BaseModel):
    project_root: Path = PROJECT_ROOT
    domain_config_path: Path = PROJECT_ROOT / "domains.yaml"
    default_domain_key: str = "ai_school"
    openai_model: str = Field(default="gpt-6-luna")
    # gpt-6-luna calls tools in Chat Completions only without reasoning.
    reasoning_effort: str | None = "none"
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    llm_timeout_seconds: float = Field(default=60, gt=0)
    llm_max_retries: int = Field(default=1, ge=0)
    turn_timeout_seconds: float = Field(default=180, gt=0)
    max_tool_rounds: int = Field(default=8, ge=1)
    checkpoint_path: Path = PROJECT_ROOT / ".langgraph" / "support_agent.sqlite"
    data_search_limit: int = Field(default=5, ge=1, le=20)
    knowledge_search_limit: int = Field(default=2, ge=1, le=5)

    @classmethod
    def from_env(cls) -> "SupportAgentSettings":
        load_project_env(PROJECT_ROOT)
        checkpoint = os.getenv("SUPPORT_AGENT_CHECKPOINTER")
        domain_config = os.getenv("SUPPORT_AGENT_DOMAIN_CONFIG")
        return cls(
            domain_config_path=Path(domain_config)
            if domain_config
            else PROJECT_ROOT / "domains.yaml",
            openai_model=os.getenv("SUPPORT_AGENT_MODEL", "gpt-6-luna"),
            reasoning_effort=optional_env("SUPPORT_AGENT_REASONING_EFFORT", "none"),
            temperature=optional_env("SUPPORT_AGENT_TEMPERATURE"),
            llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "60")),
            llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", "1")),
            turn_timeout_seconds=float(os.getenv("SUPPORT_AGENT_TURN_TIMEOUT_SECONDS", "180")),
            max_tool_rounds=int(os.getenv("SUPPORT_AGENT_MAX_TOOL_ROUNDS", "8")),
            checkpoint_path=Path(checkpoint)
            if checkpoint
            else PROJECT_ROOT / ".langgraph" / "support_agent.sqlite",
        )

    def ensure_runtime_dirs(self) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
