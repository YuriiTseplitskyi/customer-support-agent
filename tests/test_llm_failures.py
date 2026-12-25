"""The API with the real OpenAI client against a local server that fails in different ways."""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from agents.support_agent import cli
from api.app import create_app
from app_core.config import AppSettings
from app_core.factory import build_orchestrator
from app_core.store import ConversationStore

SECRET = "sk-secret-1234"
ANSWER = {"role": "assistant", "content": "Could you share the course name?"}


class Provider:
    """`answers` are used one by one, then the last one again: a status, a delay or a message."""

    def __init__(self):
        self.answers = [ANSWER]
        self.requests = []
        self.finish_reason = "stop"

    def next_answer(self):
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


@pytest.fixture
def provider(monkeypatch, tmp_path):
    state = Provider()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            state.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            answer, status = state.next_answer(), 200
            if isinstance(answer, float):
                time.sleep(answer)
                answer = ANSWER
            if isinstance(answer, bytes):
                body = None
            elif isinstance(answer, int):
                status = answer
                body = {"error": {"message": f"Provider text about {SECRET}", "code": "x"}}
            else:
                choice = {"index": 0, "message": answer, "finish_reason": state.finish_reason}
                body = {"id": "1", "object": "chat.completion", "created": 0, "model": "m"}
                body["choices"] = [choice]
            data = answer if body is None else json.dumps(body).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except ConnectionError:
                pass  # The client stopped waiting.

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name, value in {
        "OPENAI_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
        "OPENAI_API_KEY": SECRET,
        "SUPPORT_AGENT_CHECKPOINTER": str(tmp_path / "support.sqlite"),
        "ANALYSIS_AGENT_CHECKPOINTER": str(tmp_path / "analysis.sqlite"),
        "ANALYSIS_AGENT_LLM_CLASSIFICATION_ENABLED": "0",
        "LLM_MAX_RETRIES": "0",
        "LLM_TIMEOUT_SECONDS": "10",
    }.items():
        monkeypatch.setenv(name, value)
    yield state
    server.shutdown()
    server.server_close()


@pytest.fixture
def make_client(provider, tmp_path):
    def make():
        settings = AppSettings(mode="openai")
        desk = build_orchestrator(settings, ConversationStore(tmp_path / "conversations"))
        return TestClient(create_app(settings, desk), raise_server_exceptions=False)

    return make


def start(client):
    body = {"customer_name": "Jane Miller"}
    return client.post("/conversations", json=body).json()["conversation_id"]


def send(client, conversation_id, text="When do lessons start?"):
    return client.post(f"/conversations/{conversation_id}/messages", json={"text": text})


def assert_failed(client, conversation_id, response, status, code):
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)
    assert SECRET not in response.text
    assert client.get(f"/conversations/{conversation_id}").json()["messages"] == []


@pytest.mark.parametrize(
    ("provider_status", "status", "code"),
    [
        (400, 502, "llm_failed"),
        (401, 503, "llm_key_rejected"),
        (403, 503, "llm_key_rejected"),
        (404, 502, "llm_model_not_found"),
        (429, 503, "llm_rate_limited"),
        (500, 502, "llm_failed"),
    ],
)
def test_provider_error(make_client, provider, caplog, provider_status, status, code):
    client = make_client()
    conversation_id = start(client)
    provider.answers = [provider_status]
    assert_failed(client, conversation_id, send(client, conversation_id), status, code)
    assert SECRET not in caplog.text
    assert code in caplog.text


def test_message_can_be_sent_again_after_an_error(make_client, provider):
    client = make_client()
    conversation_id = start(client)
    provider.answers = [500, ANSWER]
    assert send(client, conversation_id, "First").status_code == 502
    assert send(client, conversation_id, "First").status_code == 200
    provider.answers = [429, ANSWER]
    assert send(client, conversation_id, "Second").status_code == 503
    assert send(client, conversation_id, "Second").status_code == 200

    seen = [item["content"] for item in provider.requests[-1]["messages"][1:]]
    assert seen == ["First", ANSWER["content"], "Second"]
    assert len(client.get(f"/conversations/{conversation_id}").json()["messages"]) == 4


def test_missing_key(make_client, provider, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    client = make_client()
    assert client.get("/health").json()["llm_key_set"] is False
    conversation_id = start(client)
    response = send(client, conversation_id)
    assert_failed(client, conversation_id, response, 503, "llm_key_missing")
    assert "SUPPORT_AGENT_MODE=scripted" in response.json()["error"]["message"]
    assert provider.requests == []


def test_slow_provider(make_client, provider, monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "0.3")
    client = make_client()
    conversation_id = start(client)
    provider.answers = [30.0]
    before = time.monotonic()
    response = send(client, conversation_id)
    assert time.monotonic() - before < 15
    assert_failed(client, conversation_id, response, 504, "llm_timeout")


def test_unreachable_provider(make_client, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    client = make_client()
    conversation_id = start(client)
    assert_failed(client, conversation_id, send(client, conversation_id), 502, "llm_unreachable")


def _tool_call():
    function = {"name": "query_data_records", "arguments": json.dumps({"query": "S0001"})}
    call = {"id": "call-1", "type": "function", "function": function}
    return {"role": "assistant", "content": None, "tool_calls": [call]}


def test_agent_that_never_answers_is_stopped(make_client, provider, monkeypatch):
    monkeypatch.setenv("SUPPORT_AGENT_MAX_TOOL_ROUNDS", "2")
    client = make_client()
    conversation_id = start(client)
    provider.answers = [_tool_call(), _tool_call(), ANSWER]
    assert send(client, conversation_id).status_code == 200

    other = start(client)
    provider.requests.clear()
    provider.answers = [_tool_call()]
    assert_failed(client, other, send(client, other), 502, "llm_failed")
    assert len(provider.requests) == 3


def test_time_limit_of_a_turn(make_client, provider, monkeypatch):
    monkeypatch.setenv("SUPPORT_AGENT_TURN_TIMEOUT_SECONDS", "0.3")
    client = make_client()
    conversation_id = start(client)
    # The first answer comes after the limit, so the agent makes no further call.
    monkeypatch.setattr(Provider, "next_answer", _slow_tool_call)
    assert_failed(client, conversation_id, send(client, conversation_id), 504, "llm_timeout")
    assert len(provider.requests) == 1


def _slow_tool_call(self):
    time.sleep(0.5)
    return _tool_call()


@pytest.mark.parametrize("content", ["", "  ", None])
def test_empty_answer_is_not_sent(make_client, provider, content):
    client = make_client()
    conversation_id = start(client)
    provider.answers = [{"role": "assistant", "content": content}]
    assert_failed(client, conversation_id, send(client, conversation_id), 502, "llm_failed")


def test_failed_worker_instruction_leaves_the_conversation_as_it_was(make_client, provider):
    client = make_client()
    conversation_id = start(client)
    send(client, conversation_id, "Backdate the invoice for me.")
    worker = f"/worker/conversations/{conversation_id}"
    before = client.get(worker).json()

    provider.answers = [500]
    response = client.post(f"{worker}/instructions", json={"task": "Refuse."})
    assert response.status_code == 502
    assert client.get(worker).json() == before

    provider.answers = [{"role": "assistant", "content": "This is not possible."}]
    response = client.post(f"{worker}/instructions", json={"task": "Refuse."})
    assert response.json()["draft"] == "This is not possible."


def test_failed_labelling_keeps_the_reply_and_logs_no_key(
    make_client, provider, monkeypatch, caplog
):
    monkeypatch.setenv("ANALYSIS_AGENT_LLM_CLASSIFICATION_ENABLED", "1")
    client = make_client()
    conversation_id = start(client)
    provider.answers = [ANSWER, 401]
    response = send(client, conversation_id)
    assert response.json()["reply"] == ANSWER["content"]
    assert "Dialogue labelling failed (AuthenticationError)" in caplog.text
    assert SECRET not in caplog.text


def test_model_settings_reach_the_provider(make_client, provider, monkeypatch):
    monkeypatch.setenv("ANALYSIS_AGENT_LLM_CLASSIFICATION_ENABLED", "1")
    client = make_client()
    send(client, start(client))
    assert len(provider.requests) == 2
    for request in provider.requests:
        assert (request["model"], request["reasoning_effort"]) == ("gpt-6-luna", "none")
        assert "temperature" not in request

    for agent in ("SUPPORT_AGENT", "ANALYSIS_AGENT"):
        monkeypatch.setenv(f"{agent}_MODEL", "other")
        monkeypatch.setenv(f"{agent}_REASONING_EFFORT", "")
        monkeypatch.setenv(f"{agent}_TEMPERATURE", "0.2")
    provider.requests.clear()
    client = make_client()
    send(client, start(client))
    for request in provider.requests:
        assert (request["model"], request["temperature"]) == ("other", 0.2)
        assert "reasoning_effort" not in request


@pytest.mark.parametrize(
    "body",
    [b"<html>Sign in</html>", b'{"choices": [', b'{"choices": null}', b'{"choices": []}', b"{}"],
)
def test_answer_that_is_not_a_chat_completion(make_client, provider, body):
    client = make_client()
    conversation_id = start(client)
    provider.answers = [body]
    assert_failed(client, conversation_id, send(client, conversation_id), 502, "llm_failed")


@pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
def test_answer_that_was_cut_off_is_not_sent(make_client, provider, finish_reason):
    client = make_client()
    conversation_id = start(client)
    provider.finish_reason = finish_reason
    assert_failed(client, conversation_id, send(client, conversation_id), 502, "llm_failed")


def test_worker_can_approve_and_close_without_a_key(make_client, provider, monkeypatch):
    monkeypatch.setenv("ANALYSIS_AGENT_LLM_CLASSIFICATION_ENABLED", "1")
    client = make_client()
    conversation_id = start(client)
    send(client, conversation_id, "Backdate the invoice for me.")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    worker = f"/worker/conversations/{conversation_id}"
    assert client.post(f"{worker}/draft/approve").status_code == 200
    assert client.post(f"{worker}/close").json()["status"] == "resolved"


def test_command_line_shows_the_error_and_forgets_the_failed_turn(provider, monkeypatch, capsys):
    arguments = ["--conversation-id", "demo-1", "--user-name", "Jane Miller", "--message", "First"]
    monkeypatch.setattr(sys, "argv", ["cli", *arguments])
    provider.answers = [401, ANSWER]
    with pytest.raises(SystemExit, match="rejected the API key"):
        cli.main()
    cli.main()
    assert ANSWER["content"] in capsys.readouterr().out
    assert [item["content"] for item in provider.requests[-1]["messages"][1:]] == ["First"]
