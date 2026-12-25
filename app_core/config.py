from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field, SecretStr

from agents.shared import load_project_env

from .store import PROJECT_ROOT


class AppSettings(BaseModel):
    mode: Literal["openai", "scripted"] = "openai"
    max_message_chars: int = Field(default=2000, ge=1)
    max_dialogue_messages: int = Field(default=40, ge=2)
    api_token: SecretStr | None = None

    @classmethod
    def from_env(cls) -> AppSettings:
        load_project_env(PROJECT_ROOT)
        values = {
            "mode": os.getenv("SUPPORT_AGENT_MODE"),
            "max_message_chars": os.getenv("SUPPORT_MAX_MESSAGE_CHARS"),
            "max_dialogue_messages": os.getenv("SUPPORT_MAX_DIALOGUE_MESSAGES"),
            "api_token": os.getenv("SUPPORT_API_TOKEN"),
        }
        return cls(
            **{name: value.strip() for name, value in values.items() if (value or "").strip()}
        )
