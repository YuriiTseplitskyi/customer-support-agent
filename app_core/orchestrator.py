from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

from agents.analysis_agent.contracts import (
    AnalysisTurnInput,
    DialogueMessage,
    SupportAgentSnapshot,
    WorkerDecision,
)
from agents.analysis_agent.service import AnalysisAgentService
from agents.shared.checkpoints import undo_on_error
from agents.shared.user_reply_safety import sanitize_user_reply
from agents.support_agent.contracts import SupportTurnInput, UserMetadata, WorkerInstruction
from agents.support_agent.service import SupportAgentService

from .errors import (
    ConversationChangedError,
    ConversationPausedError,
    ConversationTooLongError,
    MessageTooLongError,
    NoDraftError,
    NotWaitingError,
    as_llm_error,
)
from .store import ConversationRecord, ConversationStore


class AppOrchestrator:
    def __init__(
        self,
        store: ConversationStore,
        *,
        support_service_factory: Callable[[], SupportAgentService] = SupportAgentService.from_env,
        analysis_service_factory: Callable[
            [], AnalysisAgentService
        ] = AnalysisAgentService.from_env,
        max_message_chars: int = 2000,
        max_dialogue_messages: int = 40,
    ):
        self.store = store
        self.max_message_chars = max_message_chars
        self.max_dialogue_messages = max_dialogue_messages
        self._support_service = support_service_factory
        self._analysis_service = analysis_service_factory

    @contextmanager
    def _action(self, conversation_id: str) -> Iterator[ConversationRecord]:
        """Run one action on a conversation; nobody else can change it meanwhile."""
        with self.store.locked(conversation_id) as record:
            try:
                yield record
            except Exception as error:
                llm_error = as_llm_error(error)
                if llm_error is None:
                    raise
                raise llm_error from error

    @contextmanager
    def _support(self, conversation_id: str) -> Iterator[SupportAgentService]:
        with self._support_service() as service, undo_on_error(service.graph, conversation_id):
            yield service

    @contextmanager
    def _analysis(self, conversation_id: str) -> Iterator[AnalysisAgentService]:
        with self._analysis_service() as service, undo_on_error(service.graph, conversation_id):
            yield service

    @staticmethod
    def _sanitize_user_message(message: str) -> str:
        return sanitize_user_reply(message)

    def send_user_message(self, conversation_id: str, message: str) -> ConversationRecord:
        if len(message) > self.max_message_chars:
            raise MessageTooLongError(
                f"A message can have at most {self.max_message_chars} characters."
            )
        with self._action(conversation_id) as record:
            if record.is_paused:
                raise ConversationPausedError("The conversation waits for a support worker.")
            if len(record.messages) + 2 > self.max_dialogue_messages:
                raise ConversationTooLongError(
                    f"A conversation can have at most {self.max_dialogue_messages} messages. "
                    "Start a new one."
                )

            with (
                self._support(conversation_id) as support_service,
                self._analysis(conversation_id) as analysis_service,
            ):
                record.messages.append(DialogueMessage(role="user", content=message))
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
                    record.pending_draft = (
                        support_output.draft_message or support_output.assistant_message
                    )

                record.support_state = support_output.model_dump(mode="json")
                self._analyse(analysis_service, record)
                return self.store.save(record)

    def run_worker_instruction(
        self,
        conversation_id: str,
        instruction: WorkerInstruction,
        *,
        only_if_waiting: bool = False,
    ) -> ConversationRecord:
        with self._action(conversation_id) as record:
            if only_if_waiting and not record.is_paused:
                raise NotWaitingError("The conversation does not wait for a support worker.")
            with (
                self._support(conversation_id) as support_service,
                self._analysis(conversation_id) as analysis_service,
            ):
                self._analyse(
                    analysis_service,
                    record,
                    WorkerDecision(action="opened", notes=["Support worker started review."]),
                )
                record.worker_instruction_history.append(instruction.model_dump(mode="json"))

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
                    record.pending_draft = (
                        support_output.draft_message or support_output.assistant_message
                    )
                    return self.store.save(record)

                record.messages.append(
                    DialogueMessage(
                        role="assistant",
                        content=self._sanitize_user_message(support_output.assistant_message),
                    )
                )
                return self._resume_monitoring(
                    analysis_service,
                    record,
                    note="Support worker sent a revised reply directly to the user.",
                )

    def approve_pending_draft(
        self,
        conversation_id: str,
        draft_text: str | None = None,
        *,
        expected_updated_at: str | None = None,
    ) -> ConversationRecord:
        with self._action(conversation_id) as record:
            if expected_updated_at and expected_updated_at != record.updated_at:
                raise ConversationChangedError("The conversation changed since you read it.")
            if not record.pending_draft:
                raise NoDraftError("No draft waits for approval in this conversation.")
            approved_draft = record.pending_draft if draft_text is None else draft_text.strip()
            if not approved_draft:
                raise NoDraftError("The edited draft is empty.")

            with (
                self._support(conversation_id) as support_service,
                self._analysis(conversation_id) as analysis_service,
            ):
                sanitized_draft = self._sanitize_user_message(approved_draft)
                support_service.record_approved_reply(record.conversation_id, sanitized_draft)
                record.messages.append(DialogueMessage(role="assistant", content=sanitized_draft))
                return self._resume_monitoring(
                    analysis_service,
                    record,
                    note="Support worker approved a support-agent draft and sent it to the user.",
                )

    def mark_resolved(
        self, conversation_id: str, notes: list[str] | None = None
    ) -> ConversationRecord:
        with (
            self._action(conversation_id) as record,
            self._analysis(conversation_id) as analysis_service,
        ):
            self._analyse(
                analysis_service,
                record,
                WorkerDecision(
                    action="resolved",
                    mark_resolved=True,
                    notes=notes or ["Support worker marked the conversation as resolved."],
                ),
            )
            record.pending_review = False
            record.pending_draft = None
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
        with self._action(conversation_id) as record:
            record.resolved_labeling = {
                "status": status.strip(),
                "category": category.strip(),
                "intent": intent.strip(),
                "summary": summary.strip(),
                "updated_at": datetime.now(UTC).isoformat(),
            }
            return self.store.save(record)

    @staticmethod
    def _analyse(
        service: AnalysisAgentService,
        record: ConversationRecord,
        decision: WorkerDecision | None = None,
    ) -> None:
        output = service.invoke(
            AnalysisTurnInput(
                conversation_id=record.conversation_id,
                domain_key=record.domain_key,
                full_dialogue_snapshot=record.messages,
                support_agent_state=SupportAgentSnapshot.model_validate(record.support_state),
                worker_decision_update=decision,
            )
        )
        record.analysis_result = output.model_dump(mode="json")
        record.worker_package = (
            output.worker_package.model_dump(mode="json") if output.worker_package else None
        )
        if decision:
            record.worker_decisions.append(decision.model_dump(mode="json"))

    def _resume_monitoring(
        self, service: AnalysisAgentService, record: ConversationRecord, *, note: str
    ) -> ConversationRecord:
        record.pending_review = False
        record.pending_draft = None
        self._analyse(service, record, WorkerDecision(action="resume_monitoring", notes=[note]))
        return self.store.save(record)
