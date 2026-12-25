"""What goes in and out of the API. The customer's view holds nothing meant for the worker."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from agents.analysis_agent.contracts import AnalysisReason
from agents.support_agent.contracts import Tone, WorkerInstruction
from app_core.store import ConversationRecord

Line = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=100, pattern=r"^[^\x00-\x1f\x7f]+$"
    ),
]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Status = Literal[
    "normal", "watch", "escalated", "waiting_for_worker", "worker_reviewing", "resolved"
]


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NewConversation(Request):
    customer_name: Line


class NewMessage(Request):
    # The length limit is a setting, so the orchestrator checks it.
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Instruction(Request):
    task: Text
    constraints: list[Text] = Field(default_factory=list, max_length=20)
    notes: list[Text] = Field(default_factory=list, max_length=20)
    answer_format: Text | None = None
    tone: Tone | None = None
    review_before_send: bool = True
    regenerate: bool = True


class DraftApproval(Request):
    text: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000)]
        | None
    ) = Field(default=None, description="Send this instead of the draft.")
    updated_at: str | None = Field(
        default=None,
        description="The value you read with the draft. If it changed since, nothing is sent.",
    )


class Closing(Request):
    note: Text | None = None


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class Conversation(BaseModel):
    conversation_id: str
    customer_name: str
    status: Status
    paused: bool = Field(description="A support worker has to act before the customer can go on.")
    created_at: str
    updated_at: str
    messages: list[Message]

    @classmethod
    def from_record(cls, record: ConversationRecord) -> Conversation:
        return cls(**_common(record))


class Reply(BaseModel):
    conversation_id: str
    status: Status
    paused: bool
    reply: str | None = Field(
        description="Null when the reply is held until a support worker approves it."
    )
    mode: Literal["openai", "scripted"]


class Lookup(BaseModel):
    tool: str
    query: str | None
    result_count: int | None


class WorkerConversation(Conversation):
    category: str
    intent: str
    summary: str
    reasons: list[AnalysisReason]
    next_steps: list[str]
    suggested_instruction: WorkerInstruction | None
    draft: str | None
    last_lookups: list[Lookup]

    @classmethod
    def from_record(cls, record: ConversationRecord) -> WorkerConversation:
        analysis = record.analysis_result
        return cls(
            **_common(record),
            category=record.dialogue_category,
            intent=record.dialogue_intent,
            summary=record.last_summary,
            reasons=analysis.get("reasons", []),
            next_steps=analysis.get("possible_next_steps", []),
            suggested_instruction=analysis.get("suggested_worker_instruction"),
            draft=record.pending_draft,
            last_lookups=[
                Lookup(
                    tool=item["tool_name"],
                    query=item.get("query"),
                    result_count=item.get("result_count"),
                )
                for item in record.support_state.get("last_tool_results", [])
            ],
        )


class WorkerListItem(BaseModel):
    conversation_id: str
    customer_name: str
    status: Status
    paused: bool
    updated_at: str
    reasons: list[str]
    has_draft: bool
    summary: str

    @classmethod
    def from_record(cls, record: ConversationRecord) -> WorkerListItem:
        return cls(
            conversation_id=record.conversation_id,
            customer_name=record.user_display_name,
            status=record.status,
            paused=record.is_paused,
            updated_at=record.updated_at,
            reasons=[reason["code"] for reason in record.analysis_result.get("reasons", [])],
            has_draft=bool(record.pending_draft),
            summary=record.dialogue_summary_text,
        )


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    mode: Literal["openai", "scripted"]
    model: str | None = Field(description="Null in the scripted mode.")
    llm_key_set: bool = Field(description="Whether a key is set. It is not checked here.")


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorBody(BaseModel):
    error: ErrorDetail


def _common(record: ConversationRecord) -> dict:
    return {
        "conversation_id": record.conversation_id,
        "customer_name": record.user_display_name,
        "status": record.status,
        "paused": record.is_paused,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        "messages": [{"role": item.role, "content": item.content} for item in record.messages],
    }
