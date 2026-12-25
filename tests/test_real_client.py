"""The real ChatOpenAI clients against a local HTTP server that imitates the API."""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agents.analysis_agent.config import AnalysisAgentSettings
from agents.analysis_agent.service import AnalysisAgentService
from agents.shared.env import load_project_env
from agents.support_agent.config import SupportAgentSettings
from agents.support_agent.service import SupportAgentService
from app_core.orchestrator import AppOrchestrator
from app_core.store import ConversationStore


def _answer(request):
    if "response_format" in request:
        label = {"category": "access", "intent": "paid_but_no_access"}
        return {"role": "assistant", "content": json.dumps(label)}
    if request["messages"][-1]["role"] == "tool":
        return {"role": "assistant", "content": "I checked your account: access is blocked."}
    arguments = json.dumps({"query": "S0001", "tables": ["user_access"]})
    function = {"name": "query_data_records", "arguments": arguments}
    call = {"id": "call-1", "type": "function", "function": function}
    return {"role": "assistant", "content": None, "tool_calls": [call]}


@pytest.fixture
def api(monkeypatch):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            choice = {"index": 0, "message": _answer(request), "finish_reason": "stop"}
            body = json.dumps(
                {
                    "id": "local",
                    "object": "chat.completion",
                    "created": 0,
                    "model": request["model"],
                    "choices": [choice],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-key")
    yield requests
    server.shutdown()
    server.server_close()


def test_tool_loop_and_labelling_through_the_openai_client(api, tmp_path):
    support = SupportAgentSettings(checkpoint_path=tmp_path / "support.sqlite")
    analysis = AnalysisAgentSettings(
        checkpoint_path=tmp_path / "analysis.sqlite", llm_classification_enabled=True
    )
    desk = AppOrchestrator(
        ConversationStore(tmp_path / "conversations"),
        support_service_factory=lambda: SupportAgentService.from_env(support),
        analysis_service_factory=lambda: AnalysisAgentService.from_env(analysis),
    )
    record = desk.store.create(user_display_name="Jane Miller")
    record = desk.send_user_message(record.conversation_id, "I paid but have no access.")

    assert record.messages[-1].content == "I checked your account: access is blocked."
    assert (record.dialogue_category, record.dialogue_intent) == ("access", "paid_but_no_access")
    assert len(api) == 3
    assert {tool["function"]["name"] for tool in api[0]["tools"]} == {
        "query_data_records",
        "read_pattern_files",
        "read_reference_files",
        "read_policy_files",
    }
    assert "entitlement_sync_pending" in api[1]["messages"][-1]["content"]


def test_env_file_of_a_parent_folder_is_not_read(tmp_path, monkeypatch):
    monkeypatch.delenv("PARENT_ONLY", raising=False)
    (tmp_path / ".env").write_text("PARENT_ONLY=1\n", encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    load_project_env(project)

    assert "PARENT_ONLY" not in os.environ
