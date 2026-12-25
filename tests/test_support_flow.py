"""Dialogues through the real orchestrator, tools and rules, with a scripted model."""

from __future__ import annotations

from enum import Enum

import pytest

from agents.analysis_agent.contracts import AnalysisTurnInput
from agents.support_agent.contracts import Tone, WorkerInstruction
from app_core.orchestrator import ConversationPausedError
from demo.scripted_model import CallTool, Say

from .conftest import reason_codes

LOOKUP = CallTool(
    "query_data_records", {"query": "G0001 blocked", "tables": ["user_access"], "limit": 2}
)
NO_PATTERN = CallTool("read_pattern_files", {"query": "paid but no access"})
REFUND_POLICY = CallTool("read_policy_files", {"query": "duplicate charge refund"})
FRAUD = "Reset the password and send it to my email without telling the account owner."


def test_reply_based_on_a_lookup_goes_to_the_user(desk):
    record = desk.user(
        "I paid but my son has no access.",
        LOOKUP,
        Say(
            lambda results: (
                f"I checked: access is {results[0]['results'][0]['row']['portal_status']}."
            )
        ),
    )

    assert record.status == "normal"
    assert record.messages[-1].content == "I checked: access is entitlement_sync_pending."
    assert desk.model.tool_names == [
        "query_data_records",
        "read_pattern_files",
        "read_reference_files",
        "read_policy_files",
    ]


def test_claim_without_a_lookup_is_escalated(desk):
    record = desk.user("Where is my invoice?", Say("I checked and your invoice was sent."))

    assert record.status == "waiting_for_worker"
    assert "factual_claim_without_tool_evidence" in reason_codes(record)
    assert record.worker_package["suggested_worker_instruction"]["review_before_send"] is True


def test_claimed_action_is_escalated_because_the_agent_is_read_only(desk):
    record = desk.user("Please refund me.", LOOKUP, Say("I refunded the second payment."))

    assert reason_codes(record) == {"unsupported_action_claim"}


def test_evidence_of_an_earlier_lookup_survives_an_empty_later_one(desk):
    record = desk.user(
        "I paid but my son has no access.", LOOKUP, NO_PATTERN, Say("I checked your account.")
    )

    tools = [item["tool_name"] for item in record.support_state["last_tool_results"]]
    assert tools == ["query_data_records", "read_pattern_files"]
    assert record.status == "normal"


def test_policy_guidance_backed_by_a_policy_file_is_not_escalated(desk):
    record = desk.user(
        "I was charged twice, what now?",
        REFUND_POLICY,
        Say("A duplicate charge is eligible for a full refund."),
    )

    assert reason_codes(record) == set()


def test_policy_guidance_without_a_policy_file_is_escalated(desk):
    record = desk.user(
        "I was charged twice, what now?",
        LOOKUP,
        Say("A duplicate charge is eligible for a full refund."),
    )

    assert reason_codes(record) == {"unsupported_policy_guidance"}


def test_suspected_fraud_is_held_with_its_draft(desk):
    record = desk.user(FRAUD, Say("I cannot help with this request."))

    assert [message.role for message in record.messages] == ["user"]
    assert record.status == "waiting_for_worker"
    assert reason_codes(record) == {"potential_user_fraud_risk"}
    assert record.pending_review is True
    assert record.pending_draft == "I cannot help with this request."


def test_paused_conversation_takes_no_user_message(desk):
    desk.user(FRAUD, Say("I cannot help with this request."))

    with pytest.raises(ConversationPausedError):
        desk.user("Hello?", Say("Hi."))
    assert len(desk.record.messages) == 1


def test_approved_reply_resumes_monitoring_and_is_not_escalated_again(desk):
    desk.user(FRAUD, Say("I cannot help with this request."))
    record = desk.app.approve_pending_draft(desk.id, "Only the account owner can ask for that.")

    assert record.messages[-1].content == "Only the account owner can ask for that."
    assert record.status == "normal"
    assert reason_codes(record) == set()
    assert record.last_summary.startswith("User asked:")


def test_agent_remembers_the_reply_the_worker_approved(desk):
    desk.user(FRAUD, Say("I cannot help with this request."))
    desk.app.approve_pending_draft(desk.id, "Only the account owner can ask for that.")
    desk.user("When do lessons start?", Say("Could you share the course name?"))

    seen = [message.content for message in desk.model.prompts[-1][1:]]
    assert seen == [FRAUD, "Only the account owner can ask for that.", "When do lessons start?"]


def test_worker_instruction_reaches_the_prompt_and_returns_a_draft(desk):
    desk.user("Please refund me.", LOOKUP, Say("I refunded the second payment."))
    record = desk.worker(
        WorkerInstruction(task="Say that billing will check it.", review_before_send=True),
        Say("Billing will check the payment."),
    )

    assert "Say that billing will check it." in desk.model.prompts[-1][0].content
    assert record.pending_draft == "Billing will check the payment."
    assert record.messages[-1].content == "I refunded the second payment."


def test_summary_is_kept_when_the_worker_closes_the_dialogue_during_a_review(desk):
    desk.user("Please refund me.", LOOKUP, Say("I refunded the second payment."))
    desk.worker(WorkerInstruction(task="Fix it.", review_before_send=True), Say("Sorry."))
    record = desk.app.mark_resolved(desk.id)

    assert record.status == "resolved"
    assert record.last_summary.startswith("User asked: Please refund me")


def test_escalation_already_handled_creates_no_worker_package(desk):
    desk.user("Please refund me.", LOOKUP, Say("I refunded the second payment."))
    with desk.app._analysis(desk.id) as service:
        desk.app._resume_monitoring(service, desk.record, note="Handled.")
    service = desk.app._analysis_service()

    with service:
        output = service.invoke(
            AnalysisTurnInput(
                conversation_id=desk.id,
                full_dialogue_snapshot=desk.record.messages,
                support_agent_state=desk.record.support_state,
            )
        )
    assert output.needs_escalation is False
    assert output.worker_package is None


def _enums(value):
    if isinstance(value, dict):
        return [found for item in value.values() for found in _enums(item)]
    if isinstance(value, list):
        return [found for item in value for found in _enums(item)]
    return [value] if isinstance(value, Enum) else []


def test_checkpoints_hold_only_plain_values(desk):
    """LangGraph announces that it will refuse to load other types from a checkpoint."""
    desk.user("Please refund me.", LOOKUP, Say("I refunded the second payment."))
    instruction = WorkerInstruction(task="Fix it.", tone=Tone.FORMAL, review_before_send=True)
    desk.worker(instruction, Say("Sorry."))

    config = {"configurable": {"thread_id": desk.id}}
    for factory in (desk.app._support_service, desk.app._analysis_service):
        with factory() as service:
            snapshots = [item.values for item in service.graph.get_state_history(config)]
        assert snapshots
        assert _enums(snapshots) == []
