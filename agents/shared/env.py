from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError


def load_project_env(project_root: Path) -> None:
    """Read the project's own .env. Variables that are already set win."""
    load_dotenv(project_root / ".env", override=False)


def settings_from_env[Settings: BaseModel](
    settings: type[Settings], variables: dict[str, str], **given: object
) -> Settings:
    """Read the settings from the variables (field: name). An empty variable means the default."""
    values = {field: os.getenv(name, "").strip() for field, name in variables.items()}
    try:
        return settings(**given, **{field: value for field, value in values.items() if value})
    except ValidationError as error:
        problems = [
            f"{variables.get(str(item['loc'][0]), item['loc'][0])}: {item['msg']}"
            for item in error.errors()
        ]
        raise ValueError("; ".join(problems)) from None


def optional_env(name: str, default: str) -> str | None:
    """For a setting that can be switched off: set but empty means "do not use this"."""
    return os.getenv(name, default).strip() or None
