from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


def load_project_env(project_root: Path) -> None:
    """Read the project's own .env. Variables that are already set win."""
    load_dotenv(project_root / ".env", override=False)


def optional_env(name: str, default: str | None = None) -> str | None:
    """A variable that is set but empty means "do not use this"."""
    return os.getenv(name, default or "").strip() or None
