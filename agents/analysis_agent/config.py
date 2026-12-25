from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from agents.shared import load_project_env, optional_env, settings_from_env

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class AnalysisAgentSettings(BaseModel):
    project_root: Path = PROJECT_ROOT
    domain_config_path: Path = PROJECT_ROOT / "domains.yaml"
    analysis_policy_path: Path = PROJECT_ROOT / "analysis_rules.yaml"
    default_domain_key: str = "ai_school"
    checkpoint_path: Path = PROJECT_ROOT / ".langgraph" / "analysis_agent.sqlite"
    data_search_limit: int = Field(default=3, ge=1, le=20)
    knowledge_search_limit: int = Field(default=1, ge=1, le=5)
    llm_classification_enabled: bool = True
    openai_model: str = Field(default="gpt-6-luna")
    # gpt-6-luna calls tools in Chat Completions only without reasoning.
    reasoning_effort: str | None = "none"
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    llm_timeout_seconds: float = Field(default=60, gt=0)
    llm_max_retries: int = Field(default=1, ge=0)

    @classmethod
    def from_env(cls) -> "AnalysisAgentSettings":
        load_project_env(PROJECT_ROOT)
        variables = {
            "domain_config_path": "ANALYSIS_AGENT_DOMAIN_CONFIG",
            "analysis_policy_path": "ANALYSIS_AGENT_RULES_CONFIG",
            "checkpoint_path": "ANALYSIS_AGENT_CHECKPOINTER",
            "llm_classification_enabled": "ANALYSIS_AGENT_LLM_CLASSIFICATION_ENABLED",
            "openai_model": "ANALYSIS_AGENT_MODEL",
            "temperature": "ANALYSIS_AGENT_TEMPERATURE",
            "llm_timeout_seconds": "LLM_TIMEOUT_SECONDS",
            "llm_max_retries": "LLM_MAX_RETRIES",
        }
        effort = optional_env("ANALYSIS_AGENT_REASONING_EFFORT", "none")
        return settings_from_env(cls, variables, reasoning_effort=effort)

    def ensure_runtime_dirs(self) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
