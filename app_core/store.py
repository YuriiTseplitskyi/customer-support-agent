from __future__ import annotations

import logging
import os
import re
import time
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from filelock import FileLock, Timeout
from pydantic import BaseModel, Field, ValidationError

from agents.analysis_agent.contracts import DialogueMessage

from .errors import ConversationBusyError, ConversationNotFoundError, InvalidNameError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_STATE_ROOT = PROJECT_ROOT / ".app_state" / "conversations"
MAX_NAME_CHARS = 100
logger = logging.getLogger("support_store")
_CONVERSATION_ID = re.compile(r"conv-[0-9a-f]{8}")


def _retry_while_in_use[T](action: Callable[[], T]) -> T:
    """Windows refuses to replace a file that is open, and to open one that is being replaced."""
    for _ in range(100):
        try:
            return action()
        except PermissionError:
            time.sleep(0.01)
    return action()


def _clean_name(name: str) -> str:
    """The name becomes a line of the prompt, so line breaks and invisible characters go out."""
    visible = "".join(c for c in " ".join(name.split()) if unicodedata.category(c)[0] != "C")
    if not visible.strip() or len(visible) > MAX_NAME_CHARS:
        raise InvalidNameError(f"A name needs 1 to {MAX_NAME_CHARS} visible characters.")
    return visible.strip()


class ConversationRecord(BaseModel):
    conversation_id: str
    domain_key: str = "ai_school"
    user_display_name: str
    created_at: str
    updated_at: str
    messages: list[DialogueMessage] = Field(default_factory=list)
    support_state: dict = Field(default_factory=dict)
    analysis_result: dict = Field(default_factory=dict)
    worker_package: dict | None = None
    pending_review: bool = False
    pending_draft: str | None = None
    resolved_labeling: dict = Field(default_factory=dict)
    worker_instruction_history: list[dict] = Field(default_factory=list)
    worker_decisions: list[dict] = Field(default_factory=list)

    @property
    def status(self) -> str:
        return str(self.analysis_result.get("conversation_status", "normal"))

    @property
    def is_paused(self) -> bool:
        """A support worker has to act before the user can go on."""
        return self.pending_review or self.status in {"waiting_for_worker", "worker_reviewing"}

    @property
    def last_summary(self) -> str:
        return str(self.analysis_result.get("dialogue_summary", ""))

    @property
    def dialogue_summary_text(self) -> str:
        summary = self.last_summary
        match = re.search(r"^Summary:\s*(.+)$", summary, flags=re.MULTILINE)
        return match.group(1).strip() if match else summary

    @property
    def dialogue_category(self) -> str:
        return str(self.analysis_result.get("dialogue_category", ""))

    @property
    def dialogue_intent(self) -> str:
        return str(self.analysis_result.get("dialogue_intent", ""))

    @property
    def resolved_label_category(self) -> str:
        return str(self.resolved_labeling.get("category", ""))

    @property
    def resolved_label_intent(self) -> str:
        return str(self.resolved_labeling.get("intent", ""))

    @property
    def resolved_label_summary(self) -> str:
        return str(self.resolved_labeling.get("summary", ""))

    @property
    def resolved_label_status(self) -> str:
        return str(self.resolved_labeling.get("status", ""))


class ConversationStore:
    def __init__(self, root: Path = APP_STATE_ROOT):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, conversation_id: str) -> Path:
        return self.root / f"{conversation_id}.json"

    def _existing_path(self, conversation_id: str) -> Path:
        # The ID can come from a URL, so it is checked before it becomes a part of a path.
        if _CONVERSATION_ID.fullmatch(conversation_id):
            path = self._path(conversation_id)
            if path.exists():
                return path
        raise ConversationNotFoundError("There is no conversation with this ID.")

    @contextmanager
    def locked(self, conversation_id: str) -> Iterator[ConversationRecord]:
        """Give the conversation to one action at a time, also across the API and the UI."""
        lock = FileLock(self._existing_path(conversation_id).with_suffix(".lock"), timeout=0)
        try:
            lock.acquire()
        except Timeout:
            raise ConversationBusyError(
                "Another request for this conversation is still running."
            ) from None
        try:
            yield self.get(conversation_id)
        finally:
            lock.release()

    def create(
        self, *, user_display_name: str, domain_key: str = "ai_school"
    ) -> ConversationRecord:
        user_display_name = _clean_name(user_display_name)
        now = datetime.now(UTC).isoformat()
        conversation_id = f"conv-{uuid4().hex[:8]}"
        while self._path(conversation_id).exists():
            conversation_id = f"conv-{uuid4().hex[:8]}"
        record = ConversationRecord(
            conversation_id=conversation_id,
            domain_key=domain_key,
            user_display_name=user_display_name,
            created_at=now,
            updated_at=now,
        )
        self.save(record)
        return record

    def save(self, record: ConversationRecord) -> ConversationRecord:
        record.updated_at = datetime.now(UTC).isoformat()
        path = self._path(record.conversation_id)
        # A reader never sees a half-written file.
        temporary = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as file:
                file.write(record.model_dump_json(indent=2))
                file.flush()
                os.fsync(file.fileno())  # A power cut leaves the old file or the new one.
            _retry_while_in_use(lambda: os.replace(temporary, path))
        finally:
            temporary.unlink(missing_ok=True)
        return record

    def get(self, conversation_id: str) -> ConversationRecord:
        return self._read(self._existing_path(conversation_id))

    @staticmethod
    def _read(path: Path) -> ConversationRecord:
        text = _retry_while_in_use(lambda: path.read_text(encoding="utf-8"))
        return ConversationRecord.model_validate_json(text)

    def list(self) -> list[ConversationRecord]:
        records: list[ConversationRecord] = []
        for path in sorted(self.root.glob("*.json")):
            try:
                records.append(self._read(path))
            except (OSError, ValidationError, UnicodeDecodeError) as error:
                logger.error(
                    "Skipped the conversation file %s: %s", path.name, type(error).__name__
                )
        records.sort(key=lambda item: item.updated_at, reverse=True)
        return records
