from __future__ import annotations

import pytest

from demo.scripted_model import ScriptedChatModel, build_scripted_desk


class Desk:
    """The real application with a scripted model, one conversation and a temporary store."""

    def __init__(self, root, user_name="Jane Miller"):
        self.model = ScriptedChatModel(script=[], prompts=[])
        self.app = build_scripted_desk(
            self.model, conversations_dir=root / "conversations", checkpoints_dir=root / "graphs"
        )
        self.id = self.app.store.create(user_display_name=user_name).conversation_id

    @property
    def record(self):
        return self.app.store.get(self.id)

    def user(self, text, *steps):
        self.model.script.extend(steps)
        return self.app.send_user_message(self.id, text)

    def worker(self, instruction, *steps):
        self.model.script.extend(steps)
        return self.app.run_worker_instruction(self.id, instruction)


@pytest.fixture
def desk(tmp_path):
    return Desk(tmp_path)


def reason_codes(record):
    return {reason["code"] for reason in record.analysis_result["reasons"]}
