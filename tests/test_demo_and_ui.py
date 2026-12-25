from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from app_core.store import ConversationStore
from demo.run import run
from demo.scripted_model import build_scripted_desk


@pytest.fixture
def demo_output(tmp_path, capsys):
    run(tmp_path / "conversations", tmp_path / "graphs")
    return capsys.readouterr().out


def test_demo_covers_the_three_outcomes(demo_output, tmp_path):
    assert "no LLM was called" in demo_output
    status = {
        record.user_display_name: record.status
        for record in ConversationStore(tmp_path / "conversations").list()
    }
    assert status == {
        "Jane Miller": "resolved",
        "Carlos Rivera": "normal",
        "Oksana Petrenko": "waiting_for_worker",
    }


def test_demo_replies_hide_identifiers(demo_output, tmp_path):
    replies = [
        message.content
        for record in ConversationStore(tmp_path / "conversations").list()
        for message in record.messages
        if message.role == "assistant"
    ]
    assert any("84.10 USD for the invoice on 2026-03-05" in reply for reply in replies)
    assert not any("INV0" in reply or "@" in reply for reply in replies)


def test_ui_shows_the_paused_dialogue_to_the_worker(demo_output, tmp_path, monkeypatch):
    desk = build_scripted_desk(
        None, conversations_dir=tmp_path / "conversations", checkpoints_dir=tmp_path / "graphs"
    )
    monkeypatch.setattr("ui.streamlit_app.get_store", lambda: desk.store)
    monkeypatch.setattr("ui.streamlit_app.get_orchestrator", lambda: desk)

    app = AppTest.from_string("from ui.streamlit_app import main\nmain()", default_timeout=30)
    app.run()

    assert not app.exception
    assert app.chat_input[0].disabled
    text = " ".join(item.value for item in app.markdown)
    assert "waiting for worker" in text
    assert "unsupported action claim" in text

    next(button for button in app.button if button.label == "Mark resolved").click().run()

    assert not app.exception
    assert desk.store.list()[0].status == "resolved"
