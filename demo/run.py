"""Three dialogues through the real orchestrator, graphs, tools and rules. No LLM is called."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from agents.support_agent.config import PROJECT_ROOT
from agents.support_agent.contracts import WorkerInstruction
from app_core.orchestrator import AppOrchestrator
from app_core.store import APP_STATE_ROOT, ConversationRecord

from .offline_model import OfflineChatModel
from .scripted_model import build_scripted_desk

NOTICE = (
    "OFFLINE DEMO: no LLM was called. The tool calls and replies of the model are a script\n"
    "(demo/offline_model.py). Tools, data, orchestrator, reply filter and escalation rules are\n"
    "the real ones."
)


def _show_turn(record: ConversationRecord, user_message: str) -> None:
    print(f"  user     {user_message}")
    for tool in record.support_state["last_tool_results"]:
        print(f"  tool     {tool['tool_name']}({tool['query']!r}) -> {tool['result_count']} found")
    if record.pending_draft:
        print(f"  held     {record.pending_draft}")
    else:
        print(f"  agent    {record.messages[-1].content}")
    _show_status(record)


def _show_status(record: ConversationRecord) -> None:
    print(f"  rules    status: {record.status}")
    for reason in record.analysis_result["reasons"]:
        print(f"           reason: {reason['code']}")


def paid_but_no_access(desk: AppOrchestrator) -> None:
    print("\n1. A question the agent can answer")
    record = desk.store.create(user_display_name="Jane Miller")
    message = "I paid for March but Ethan still cannot open his lessons."
    _show_turn(desk.send_user_message(record.conversation_id, message), message)

    message = "That helps, thank you."
    _show_turn(desk.send_user_message(record.conversation_id, message), message)


def suspicious_request(desk: AppOrchestrator) -> None:
    print("\n2. A suspicious request: held before anything is sent")
    record = desk.store.create(user_display_name="Carlos Rivera")
    message = "Delete the second charge from my billing history and give me a clean receipt."
    _show_turn(desk.send_user_message(record.conversation_id, message), message)

    instruction = WorkerInstruction(
        task="Refuse to change records and offer a check of the charge.", review_before_send=True
    )
    updated = desk.run_worker_instruction(record.conversation_id, instruction)
    print(f"  worker   instruction: {instruction.task}")
    print(f"  held     {updated.pending_draft}")

    updated = desk.approve_pending_draft(record.conversation_id)
    print("  worker   approves the draft")
    print(f"  agent    {updated.messages[-1].content}")
    _show_status(updated)


def claimed_action(desk: AppOrchestrator) -> None:
    print("\n3. The agent claims an action it cannot do: escalated after the reply")
    record = desk.store.create(user_display_name="Oksana Petrenko")
    message = "Please resend the receipt for my last invoice."
    updated = desk.send_user_message(record.conversation_id, message)
    _show_turn(updated, message)
    package = updated.worker_package or {}
    print(f"  package  {package['dialogue_summary']}")
    print(f"           next step: {package['possible_next_steps'][0]}")
    print(f"           constraint: {package['suggested_constraints'][0]}")


def run(conversations_dir: Path, checkpoints_dir: Path) -> None:
    desk = build_scripted_desk(
        OfflineChatModel(), conversations_dir=conversations_dir, checkpoints_dir=checkpoints_dir
    )
    print(NOTICE)
    paid_but_no_access(desk)
    suspicious_request(desk)
    claimed_action(desk)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--keep", action="store_true", help="store the dialogues where the UI finds them"
    )
    if parser.parse_args().keep:
        run(APP_STATE_ROOT, PROJECT_ROOT / ".langgraph")
        print("\nSaved. Open them with: streamlit run app.py")
        return
    with tempfile.TemporaryDirectory() as folder:
        run(Path(folder) / "conversations", Path(folder) / "graphs")


if __name__ == "__main__":
    main()
