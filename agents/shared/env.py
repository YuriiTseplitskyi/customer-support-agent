from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv


def load_project_env(project_root: Path) -> None:
    """Read the project's own .env. Variables that are already set win."""
    load_dotenv(project_root / ".env", override=False)
