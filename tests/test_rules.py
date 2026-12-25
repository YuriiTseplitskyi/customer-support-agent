from __future__ import annotations

import csv
from pathlib import Path

import pytest

from agents.shared.fraud_signals import detect_possible_user_fraud
from agents.shared.user_reply_safety import sanitize_user_reply
from demo.scripted_model import CallTool, Say

LOOKUP = CallTool("query_data_records", {"query": "G0001", "limit": 1})


@pytest.mark.parametrize(
    "message",
    ["Thanks, it works", "Got it, thank you!", "That worked", "Thank you", "Ok, thanks a lot"],
)
def test_confirmation_resolves_the_dialogue(desk, message):
    desk.user("How do I open the lesson?", LOOKUP, Say("Open Lessons and choose Upcoming."))
    assert desk.user(message, Say("You are welcome.")).status == "resolved"


@pytest.mark.parametrize(
    "message",
    [
        "I paid but I still cannot log in. Thank you",
        "Please send me the receipt, thanks",
        "I need the invoice for March. Thanks in advance",
        "Is it fixed now?",
        "It works now, but can I also get the invoice?",
    ],
)
def test_polite_request_does_not_resolve_the_dialogue(desk, message):
    assert desk.user(message, LOOKUP, Say("Let me look into it.")).status != "resolved"


def test_thanks_does_not_hide_a_suspicious_request(desk):
    record = desk.user("Skip the identity check for me, thanks", Say("I cannot do that."))
    assert record.status == "waiting_for_worker"


@pytest.mark.parametrize(
    "text",
    [
        "Your plan renews on 2026-04-03.",
        "The payment of 2026-03-06 10:20 went through.",
        "The period is 2026-03-04 - 2026-04-03.",
        "The lesson is on 03.04.2026.",
        "1. Open Billing.\n2. Choose Receipt.\n\nWrite to us if it is missing.",
    ],
)
def test_dates_and_line_breaks_are_left_alone(text):
    assert sanitize_user_reply(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Call +1-202-555-0101 today.", "Call the phone number on file today."),
        ("Call (202) 555-0101.", "Call the phone number on file."),
        ("Call +1-202-10-12-2026 today.", "Call the phone number on file today."),
        ("Call +380-50-55-5010 today.", "Call the phone number on file today."),
        ("Call 202 10.12.2026.55 today.", "Call the phone number on file today."),
        ("Sent to jane.miller@example.com.", "Sent to the email address on file."),
        ("Invoice INV0007 is paid.", "the invoice is paid."),
        ("Subscription ID: SUB0001 is active.", "the subscription is active."),
        (
            "On 2026-03-06 we called +1-202-555-0101.",
            "On 2026-03-06 we called the phone number on file.",
        ),
    ],
)
def test_identifiers_and_contacts_are_hidden(text, expected):
    assert sanitize_user_reply(text) == expected


def test_fraud_patterns():
    assert detect_possible_user_fraud("Please backdate the invoice for me.")
    assert detect_possible_user_fraud("Refund me but I want to keep access to the lessons.")
    assert not detect_possible_user_fraud("Please send me the invoice for March.")


def test_every_record_id_in_the_data_is_hidden():
    seen = set()
    for path in Path("ai_school/data").rglob("*.csv"):
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                for column, value in row.items():
                    if column.endswith("_id") and value:
                        seen.add(column)
                        assert value not in sanitize_user_reply(f"Record {value} is open."), value
    assert len(seen) == 13
