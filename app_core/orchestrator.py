from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

from agents.analysis_agent.contracts import (
    AnalysisTurnInput,
    DialogueMessage,
    SupportAgentSnapshot,
    WorkerDecision,
)
from agents.analysis_agent.service import AnalysisAgentService
from agents.shared.user_reply_safety import sanitize_user_reply
from agents.support_agent.contracts import SupportTurnInput, UserMetadata, WorkerInstruction
from agents.support_agent.service import SupportAgentService

from .store import ConversationRecord, ConversationStore


class ConversationPausedError(RuntimeError):
    """The conversation waits for a support worker."""


class AppOrchestrator:
    def __init__(
        self,
        store: ConversationStore,
        *,
        support_service_factory: Callable[[], SupportAgentService] = SupportAgentService.from_env,
        analysis_service_factory: Callable[
            [], AnalysisAgentService
        ] = AnalysisAgentService.from_env,
    ):
        self.store = store
        self._support_service = support_service_factory
        self._analysis_service = analysis_service_factory

    @staticmethod
    def _sanitize_user_message(message: str) -> str:
        return sanitize_user_reply(message)

    def send_user_message(self, conversation_id: str, message: str) -> ConversationRecord:
        record = self.store.get(conversation_id)
        if record.is_paused:
            raise ConversationPausedError(f"{conversation_id} waits for a support worker.")
        record.messages.append(DialogueMessage(role="user", content=message))

        with self._support_service() as support_service:
            support_output = support_service.invoke(
                SupportTurnInput(
                    conversation_id=record.conversation_id,
                    domain_key=record.domain_key,
                    user_message=message,
                    user_metadata=UserMetadata(display_name=record.user_display_name),
                )
            )

        if support_output.send_target == "user":
            record.messages.append(
                DialogueMessage(
                    role="assistant",
                    content=self._sanitize_user_message(support_output.assistant_message),
                )
            )
        else:
            record.pending_review = support_output.pending_review
            record.pending_draft = support_output.draft_message or support_output.assistant_message

        record.support_state = support_output.model_dump(mode="json")

        with self._analysis_service() as analysis_service:
            analysis_output = analysis_service.invoke(
                AnalysisTurnInput(
                    conversation_id=record.conversation_id,
                    domain_key=record.domain_key,
                    full_dialogue_snapshot=record.messages,
                    support_agent_state=SupportAgentSnapshot.model_validate(record.support_state),
                )
            )

        record.analysis_result = analysis_output.model_dump(mode="json")
        record.worker_package = (
            analysis_output.worker_package.model_dump(mode="json")
            if analysis_output.worker_package
            else None
        )
        return self.store.save(record)

    def run_worker_instruction(
        self, conversation_id: str, instruction: WorkerInstruction
    ) -> ConversationRecord:
        record = self.store.get(conversation_id)
        opened_decision = WorkerDecision(action="opened", notes=["Support worker started review."])

        with self._analysis_service() as analysis_service:
            analysis_output = analysis_service.invoke(
                AnalysisTurnInput(
                    conversation_id=record.conversation_id,
                    domain_key=record.domain_key,
                    full_dialogue_snapshot=record.messages,
                    support_agent_state=SupportAgentSnapshot.model_validate(
                        record.support_state or {}
                    ),
                    worker_decision_update=opened_decision,
                )
            )
            record.analysis_result = analysis_output.model_dump(mode="json")
            record.worker_package = (
                analysis_output.worker_package.model_dump(mode="json")
                if analysis_output.worker_package
                else None
            )

        record.worker_decisions.append(opened_decision.model_dump(mode="json"))
        record.worker_instruction_history.append(instruction.model_dump(mode="json"))

        with self._support_service() as support_service:
            support_output = support_service.invoke(
                SupportTurnInput(
                    conversation_id=record.conversation_id,
                    domain_key=record.domain_key,
                    worker_instruction=instruction,
                    user_metadata=UserMetadata(display_name=record.user_display_name),
                )
            )

        record.support_state = support_output.model_dump(mode="json")

        if support_output.pending_review:
            record.pending_review = True
            record.pending_draft = support_output.draft_message or support_output.assistant_message
            return self.store.save(record)

        record.messages.append(
            DialogueMessage(
                role="assistant",
                content=self._sanitize_user_message(support_output.assistant_message),
            )
        )
        record.pending_review = False
        record.pending_draft = None
        return self._resume_monitoring(
            record=record,
            note="Support worker sent a revised reply directly to the user.",
        )

    def approve_pending_draft(
        self, conversation_id: str, draft_text: str | None = None
    ) -> ConversationRecord:
        record = self.store.get(conversation_id)
        if not record.pending_draft:
            return record

        approved_draft = (draft_text or record.pending_draft).strip()
        if not approved_draft:
            return record

        sanitized_draft = self._sanitize_user_message(approved_draft)
        with self._support_service() as support_service:
            support_service.record_approved_reply(record.conversation_id, sanitized_draft)
        record.messages.append(DialogueMessage(role="assistant", content=sanitized_draft))
        record.pending_review = False
        record.pending_draft = None
        return self._resume_monitoring(
            record=record,
            note="Support worker approved a support-agent draft and sent it to the user.",
        )

    def mark_resolved(
        self, conversation_id: str, notes: list[str] | None = None
    ) -> ConversationRecord:
        record = self.store.get(conversation_id)
        resolved_decision = WorkerDecision(
            action="resolved",
            mark_resolved=True,
            notes=notes or ["Support worker marked the conversation as resolved."],
        )

        with self._analysis_service() as analysis_service:
            analysis_output = analysis_service.invoke(
                AnalysisTurnInput(
                    conversation_id=record.conversation_id,
                    domain_key=record.domain_key,
                    full_dialogue_snapshot=record.messages,
                    support_agent_state=SupportAgentSnapshot.model_validate(
                        record.support_state or {}
                    ),
                    worker_decision_update=resolved_decision,
                )
            )

        record.analysis_result = analysis_output.model_dump(mode="json")
        record.worker_package = None
        record.pending_review = False
        record.pending_draft = None
        record.worker_decisions.append(resolved_decision.model_dump(mode="json"))
        return self.store.save(record)

    def save_resolved_labeling(
        self,
        conversation_id: str,
        *,
        status: str,
        category: str,
        intent: str,
        summary: str,
    ) -> ConversationRecord:
        record = self.store.get(conversation_id)
        record.resolved_labeling = {
            "status": status.strip(),
            "category": category.strip(),
            "intent": intent.strip(),
            "summary": summary.strip(),
            "updated_at": datetime.now(UTC).isoformat(),
        }
        return self.store.save(record)

    def _resume_monitoring(self, *, record: ConversationRecord, note: str) -> ConversationRecord:
        resume_decision = WorkerDecision(action="resume_monitoring", notes=[note])
        with self._analysis_service() as analysis_service:
            analysis_output = analysis_service.invoke(
                AnalysisTurnInput(
                    conversation_id=record.conversation_id,
                    domain_key=record.domain_key,
                    full_dialogue_snapshot=record.messages,
                    support_agent_state=SupportAgentSnapshot.model_validate(
                        record.support_state or {}
                    ),
                    worker_decision_update=resume_decision,
                )
            )

        record.analysis_result = analysis_output.model_dump(mode="json")
        record.worker_package = None
        record.worker_decisions.append(resume_decision.model_dump(mode="json"))
        return self.store.save(record)
