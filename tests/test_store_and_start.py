from __future__ import annotations

import sys
import threading

import pytest
from streamlit.testing.v1 import AppTest

from agents.support_agent.config import SupportAgentSettings
from api import __main__ as api_main
from app_core.config import AppSettings
from app_core.factory import build_orchestrator
from app_core.store import ConversationStore


def test_reader_never_sees_a_half_written_conversation(tmp_path):
    store = ConversationStore(tmp_path)
    record = store.create(user_display_name="Jane Miller")
    record.resolved_labeling = {"summary": "x" * 200_000}
    stop = threading.Event()
    failures = []

    def write():
        try:
            while not stop.is_set():
                store.save(record)
        except Exception as error:
            failures.append(error)

    writer = threading.Thread(target=write)
    writer.start()
    try:
        for _ in range(200):
            assert store.get(record.conversation_id).user_display_name == "Jane Miller"
            assert len(store.list()) == 1
    finally:
        stop.set()
        writer.join()
    assert failures == []
    assert [path.name for path in tmp_path.iterdir()] == [f"{record.conversation_id}.json"]


def test_failed_save_keeps_the_old_state(desk, monkeypatch):
    from demo.scripted_model import Say

    monkeypatch.setattr("app_core.store.os.replace", _no_space)
    with pytest.raises(OSError):
        desk.user("First", Say("Could you share the course name?"))
    monkeypatch.undo()

    assert desk.record.messages == []
    desk.user("First", Say("Could you share the course name?"))
    assert [message.content for message in desk.model.prompts[-1][1:]] == ["First"]


def _no_space(*args):
    raise OSError(28, "No space left on device")


def test_settings_from_the_environment(monkeypatch):
    monkeypatch.setenv("SUPPORT_AGENT_MODE", " scripted ")
    monkeypatch.setenv("SUPPORT_MAX_MESSAGE_CHARS", "50")
    monkeypatch.setenv("SUPPORT_MAX_DIALOGUE_MESSAGES", "6")
    monkeypatch.setenv("SUPPORT_API_TOKEN", "")
    settings = AppSettings.from_env()
    desk = build_orchestrator(settings)
    assert (settings.mode, settings.api_token) == ("scripted", None)
    assert (desk.max_message_chars, desk.max_dialogue_messages) == (50, 6)


@pytest.fixture
def start_api(monkeypatch):
    started = {}
    monkeypatch.setattr(api_main.uvicorn, "run", lambda app, **where: started.update(where))
    monkeypatch.setenv("SUPPORT_AGENT_MODE", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("SUPPORT_API_TOKEN", "")

    def start(*arguments):
        monkeypatch.setattr(sys, "argv", ["api", *arguments])
        api_main.main()
        return started

    return start


def test_api_listens_on_localhost_and_warns_about_the_key(start_api, caplog):
    assert start_api() == {"host": "127.0.0.1", "port": 8000}
    assert "OPENAI_API_KEY is not set" in caplog.text
    assert "SUPPORT_API_TOKEN" not in caplog.text


def test_api_open_to_the_network_warns_about_the_token(start_api, caplog):
    start_api("--scripted", "--host", "0.0.0.0")
    assert "without SUPPORT_API_TOKEN" in caplog.text
    assert "OPENAI_API_KEY" not in caplog.text


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("SUPPORT_AGENT_MODE", "gpt"),
        ("SUPPORT_MAX_MESSAGE_CHARS", "many"),
        ("SUPPORT_AGENT_TEMPERATURE", "warm"),
        ("LLM_TIMEOUT_SECONDS", "0"),
        ("LLM_MAX_RETRIES", "one"),
        ("SUPPORT_API_TOKEN", "ключ"),
        ("SUPPORT_AGENT_DOMAIN_CONFIG", "missing.yaml"),
        ("ANALYSIS_AGENT_RULES_CONFIG", "missing.yaml"),
        ("SUPPORT_AGENT_CHECKPOINTER", "README.md/support.sqlite"),
    ],
)
def test_wrong_setting_stops_the_start(start_api, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit, match="Wrong setting") as stopped:
        start_api()
    assert name.rsplit("_", 1)[0] in str(stopped.value) or value in str(stopped.value)


def test_empty_variable_means_the_default(monkeypatch):
    for name in ("LLM_TIMEOUT_SECONDS", "SUPPORT_AGENT_MODEL", "SUPPORT_AGENT_MAX_TOOL_ROUNDS"):
        monkeypatch.setenv(name, "")
    settings = SupportAgentSettings.from_env()
    assert (settings.llm_timeout_seconds, settings.max_tool_rounds) == (60, 8)
    assert settings.openai_model


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPPORT_AGENT_CHECKPOINTER", str(tmp_path / "support.sqlite"))
    monkeypatch.setenv("ANALYSIS_AGENT_CHECKPOINTER", str(tmp_path / "analysis.sqlite"))
    monkeypatch.setenv("OPENAI_API_KEY", "")
    store = ConversationStore(tmp_path / "conversations")
    store.create(user_display_name="Jane Miller")
    monkeypatch.setattr("ui.streamlit_app.get_store", lambda: store)
    app = AppTest.from_string("from ui.streamlit_app import main\nmain()", default_timeout=30)
    return app, store


def test_ui_answers_in_the_scripted_mode(ui, monkeypatch):
    monkeypatch.setenv("SUPPORT_AGENT_MODE", "scripted")
    app, store = ui
    app.run()
    app.chat_input[0].set_value("I paid but my son has no access.").run()
    assert not app.exception
    assert "Scripted mode" in app.info[0].value
    assert len(store.list()[0].messages) == 2


def test_ui_shows_an_error_instead_of_a_traceback(ui, monkeypatch):
    monkeypatch.setenv("SUPPORT_AGENT_MODE", "openai")
    app, store = ui
    app.run()
    app.chat_input[0].set_value("Hello").run()
    assert not app.exception
    assert "OPENAI_API_KEY is not set" in app.error[0].value
    assert store.list()[0].messages == []


def test_ui_names_a_wrong_setting(ui, monkeypatch):
    monkeypatch.setenv("SUPPORT_AGENT_MODE", "gpt")
    app, _ = ui
    app.run()
    assert not app.exception
    assert "SUPPORT_AGENT_MODE" in app.error[0].value
