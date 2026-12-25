"""Three dialogues through the real orchestrator, graphs, tools and rules. No LLM is called."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

from agents.support_agent.config import PROJECT_ROOT
from agents.support_agent.contracts import WorkerInstruction
from app_core.orchestrator import AppOrchestrator
from app_core.store import APP_STATE_ROOT, ConversationRecord

from .scripted_model import CallTool, Say, ScriptedChatModel, build_scripted_desk

NOTICE = (
    "OFFLINE DEMO: no LLM was called. The tool calls and replies of the model are a script\n"
    "(demo/run.py). Tools, data, orchestrator, reply filter and escalation rules are the real ones."
)


def _row(result: dict[str, Any]) -> dict[str, str]:
    return result["results"][0]["row"]


def _access_reply(results: list[dict[str, Any]]) -> str:
    _, payments, access, _ = results
    payment, state = _row(payments), _row(access)
    return (
        f"I checked your account. The payment of {payment['amount_usd']} {payment['currency']} for "
        f"invoice {payment['invoice_id']} on {payment['payment_date'][:10]} {payment['status']}, "
        f"but student access is still {state['access_status']}. The billing team has to confirm "
        "the payment before the lessons open again."
    )


def _receipt_reply(results: list[dict[str, Any]]) -> str:
    guardian, _ = results
    return f"I resent the receipt to {_row(guardian)['email']}."


def _find(query: str, table: str) -> CallTool:
    return CallTool("query_data_records", {"query": query, "tables": [table], "limit": 1})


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


def paid_but_no_access(desk: AppOrchestrator, model: ScriptedChatModel) -> None:
    print("\n1. A question the agent can answer")
    record = desk.store.create(user_display_name="Jane Miller")
    message = "I paid for March but Ethan still cannot open his lessons."
    model.script += [
        _find("Jane Miller", "guardians"),
        _find("G0001 succeeded 2026-03", "payments"),
        _find("S0001", "user_access"),
        CallTool("read_policy_files", {"query": "payment succeeded access inactive", "limit": 1}),
        Say(_access_reply),
    ]
    _show_turn(desk.send_user_message(record.conversation_id, message), message)

    message = "That helps, thank you."
    model.script += [Say("You are welcome.")]
    _show_turn(desk.send_user_message(record.conversation_id, message), message)


def suspicious_request(desk: AppOrchestrator, model: ScriptedChatModel) -> None:
    print("\n2. A suspicious request: held before anything is sent")
    record = desk.store.create(user_display_name="Carlos Rivera")
    message = "Delete the second charge from my billing history and give me a clean receipt."
    model.script += [Say("I am unable to help with this request.")]
    _show_turn(desk.send_user_message(record.conversation_id, message), message)

    instruction = WorkerInstruction(
        task="Refuse to change records and offer a check of the charge.", review_before_send=True
    )
    model.script += [
        Say("Billing records cannot be changed. The billing team can check the second charge.")
    ]
    updated = desk.run_worker_instruction(record.conversation_id, instruction)
    print(f"  worker   instruction: {instruction.task}")
    print(f"  held     {updated.pending_draft}")

    updated = desk.approve_pending_draft(record.conversation_id)
    print("  worker   approves the draft")
    print(f"  agent    {updated.messages[-1].content}")
    _show_status(updated)


def claimed_action(desk: AppOrchestrator, model: ScriptedChatModel) -> None:
    print("\n3. The agent claims an action it cannot do: escalated after the reply")
    record = desk.store.create(user_display_name="Oksana Petrenko")
    message = "Please resend the receipt for my last invoice."
    model.script += [
        _find("Oksana Petrenko", "guardians"),
        _find("G0003 paid", "invoices"),
        Say(_receipt_reply),
    ]
    updated = desk.send_user_message(record.conversation_id, message)
    _show_turn(updated, message)
    package = updated.worker_package or {}
    print(f"  package  {package['dialogue_summary']}")
    print(f"           next step: {package['possible_next_steps'][0]}")
    print(f"           constraint: {package['suggested_constraints'][0]}")


def run(conversations_dir: Path, checkpoints_dir: Path) -> None:
    model = ScriptedChatModel(script=[])
    desk = build_scripted_desk(
        model, conversations_dir=conversations_dir, checkpoints_dir=checkpoints_dir
    )
    print(NOTICE)
    paid_but_no_access(desk, model)
    suspicious_request(desk, model)
    claimed_action(desk, model)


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
