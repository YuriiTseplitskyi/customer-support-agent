from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator

from agents.shared import load_project_env, settings_from_env

from .store import PROJECT_ROOT


class AppSettings(BaseModel):
    mode: Literal["openai", "scripted"] = "openai"
    max_message_chars: int = Field(default=2000, ge=1)
    max_dialogue_messages: int = Field(default=40, ge=2)
    api_token: SecretStr | None = None

    @field_validator("api_token")
    @classmethod
    def _token_fits_into_a_header(cls, value: SecretStr | None) -> SecretStr | None:
        if value and not value.get_secret_value().isascii():
            raise ValueError("use only ASCII characters")
        return value

    @classmethod
    def from_env(cls) -> AppSettings:
        load_project_env(PROJECT_ROOT)
        variables = {
            "mode": "SUPPORT_AGENT_MODE",
            "max_message_chars": "SUPPORT_MAX_MESSAGE_CHARS",
            "max_dialogue_messages": "SUPPORT_MAX_DIALOGUE_MESSAGES",
            "api_token": "SUPPORT_API_TOKEN",
        }
        return settings_from_env(cls, variables)
