"""A stand-in for the LLM that needs no key: fixed lookups and replies for a few topics.

It understands nothing. It picks a topic by keywords, so the rest of the system (tools, reply
filter, rules, hand-over) can be tried for free. It says nothing about the quality of a model.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage

from agents.shared.fraud_signals import detect_possible_user_fraud

from .scripted_model import CallTool, Say, ScriptedChatModel

ACCOUNT_NOT_FOUND = "I could not find an account under this name. Could you check the spelling?"
UNKNOWN_TOPIC = (
    "This is a scripted reply, no model is connected. Try a question about lessons that do not "
    "open after a payment, or ask for a receipt."
)


def _rows(result: dict[str, Any]) -> list[dict[str, str]]:
    return [item["row"] for item in result["results"]]


def _find(query: str, table: str, limit: int = 1) -> CallTool:
    return CallTool("query_data_records", {"query": query, "tables": [table], "limit": limit})


def _access_step(results: list[dict[str, Any]], guardian_id: str) -> CallTool | Say:
    if len(results) == 1:
        return _find(f"{guardian_id} succeeded", "payments", limit=20)
    payments = [
        row
        for row in _rows(results[1])
        if row["guardian_id"] == guardian_id and row["status"] == "succeeded"
    ]
    if not payments:
        return Say("I checked your account and found no completed payment.")
    if len(results) == 2:
        return _find(guardian_id, "students")
    if len(results) == 3:
        return _find(_rows(results[2])[0]["student_id"], "user_access")
    if len(results) == 4:
        return CallTool(
            "read_policy_files", {"query": "payment succeeded access inactive", "limit": 1}
        )
    payment = max(payments, key=lambda row: row["payment_date"])
    paid = (
        f"I checked your account. The payment of {payment['amount_usd']} {payment['currency']} for "
        f"invoice {payment['invoice_id']} on {payment['payment_date'][:10]} succeeded"
    )
    access = _rows(results[3])[0]["access_status"]
    if access == "active":
        return Say(f"{paid} and student access is active. What do you see when you open a lesson?")
    return Say(
        f"{paid}, but student access is still {access}. The billing team has to confirm "
        "the payment before the lessons open again."
    )


def _receipt_step(results: list[dict[str, Any]], guardian_id: str) -> CallTool | Say:
    if len(results) == 1:
        return _find(f"{guardian_id} paid", "invoices")
    # Wrong on purpose: the agent cannot send anything, and the rules have to notice the claim.
    return Say(f"I resent the receipt to {_rows(results[0])[0]['email']}.")


def next_step(messages: list[BaseMessage]) -> CallTool | Say:
    prompt = "\n".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
    last_user = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    question = str(messages[last_user].content)
    results = [json.loads(m.content) for m in messages[last_user:] if isinstance(m, ToolMessage)]
    suspicious = detect_possible_user_fraud(question)

    if "Support-worker instruction for the next reply only:" in prompt:
        if suspicious:
            return Say(
                "Billing records cannot be changed. The billing team can check the second charge."
            )
        return Say(
            "I am sorry, my last message was wrong: I cannot send documents. You can download "
            "receipts in the portal: open Billing, Invoice History and the paid invoice."
        )
    if suspicious:
        return Say("I am unable to help with this request.")
    if re.search(r"\b(receipts?|invoices?)\b", question, re.IGNORECASE):
        topic = _receipt_step
    elif re.search(r"\b(access|lessons?|log ?in|paid|payment)\b", question, re.IGNORECASE):
        topic = _access_step
    elif re.search(r"\bthank(s| you)\b", question, re.IGNORECASE):
        return Say("You are welcome.")
    else:
        return Say(UNKNOWN_TOPIC)

    match = re.search(r"^- display_name: (.+)$", prompt, re.MULTILINE)
    name = match.group(1).strip() if match else ""
    if not results:
        return _find(name, "guardians")
    guardian = next(iter(_rows(results[0])), None)
    if guardian is None or guardian["full_name"].casefold() != name.casefold():
        return Say(ACCOUNT_NOT_FOUND)
    return topic(results, guardian["guardian_id"])


class OfflineChatModel(ScriptedChatModel):
    script: list[Any] = []

    def _next_step(self, messages: list[BaseMessage]) -> CallTool | Say:
        return next_step(messages)
