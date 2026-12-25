from __future__ import annotations

import hmac
import logging
import traceback

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer
from pydantic import SecretStr
from starlette.exceptions import HTTPException

from agents.support_agent.config import SupportAgentSettings
from agents.support_agent.contracts import WorkerInstruction
from app_core.config import AppSettings
from app_core.errors import AppError
from app_core.factory import build_orchestrator, llm_key_is_set
from app_core.orchestrator import AppOrchestrator

from .schemas import (
    Closing,
    Conversation,
    DraftApproval,
    ErrorBody,
    Health,
    Instruction,
    NewConversation,
    NewMessage,
    Reply,
    WorkerConversation,
    WorkerListItem,
)

logger = logging.getLogger("support_api")

MAX_BODY_BYTES = 1_000_000
OPEN_PATHS = {"/health", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}

STATUS_BY_CODE = {
    "unauthorized": 401,
    "conversation_not_found": 404,
    "conversation_paused": 409,
    "conversation_busy": 409,
    "conversation_too_long": 409,
    "conversation_changed": 409,
    "not_waiting": 409,
    "body_too_large": 413,
    "no_draft": 409,
    "message_too_long": 422,
    "invalid_name": 422,
    "llm_key_missing": 503,
    "llm_key_rejected": 503,
    "llm_rate_limited": 503,
    "llm_model_not_found": 502,
    "llm_unreachable": 502,
    "llm_failed": 502,
    "llm_timeout": 504,
}

DESCRIPTION = (
    "A support agent answers customers from account data and policies; a second agent checks every "
    "turn and hands the dialogue to a support worker when a person has to step in."
)

BEARER = HTTPBearer(auto_error=False, description="Needed only if SUPPORT_API_TOKEN is set.")


class UnauthorizedError(AppError):
    code = "unauthorized"


def _error(status: int, code: str, message: str, headers: dict | None = None) -> JSONResponse:
    content = {"error": {"code": code, "message": message}}
    return JSONResponse(content, status_code=status, headers=headers)


def _errors(*codes: int) -> dict:
    return {code: {"model": ErrorBody} for code in codes}


def _body_is_too_large(request: Request) -> bool:
    if "transfer-encoding" in request.headers:
        return True  # The size is not known before the body is read.
    return int(request.headers.get("content-length", 0)) > MAX_BODY_BYTES


def _check_token(request: Request, token: SecretStr | None) -> None:
    if token is None or request.url.path in OPEN_PATHS:
        return
    given = request.headers.get("authorization", "")
    expected = f"Bearer {token.get_secret_value()}"
    if not hmac.compare_digest(given.encode(), expected.encode()):
        raise UnauthorizedError("Send the access token: 'Authorization: Bearer <token>'.")


def _add_middleware(app: FastAPI, token: SecretStr | None) -> None:
    @app.middleware("http")
    async def check_and_hide_unexpected_errors(request: Request, call_next):
        try:
            _check_token(request, token)
            if _body_is_too_large(request):
                return _error(
                    STATUS_BY_CODE["body_too_large"],
                    "body_too_large",
                    f"Send a body of a known length, at most {MAX_BODY_BYTES} bytes.",
                )
            return await call_next(request)
        except UnauthorizedError as error:
            headers = {"WWW-Authenticate": "Bearer"}
            return _error(STATUS_BY_CODE[error.code], error.code, str(error), headers)
        except Exception as error:
            # The text of an error can hold customer data or a part of a key, so it is not logged.
            place = traceback.extract_tb(error.__traceback__)[-1]
            logger.error(
                "%s %s failed: %s at %s:%s",
                request.method,
                request.url.path,
                type(error).__name__,
                place.filename,
                place.lineno,
            )
            return _error(500, "internal_error", "The request failed. See the log of the server.")


def _add_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def app_error(request: Request, error: AppError) -> JSONResponse:
        status = STATUS_BY_CODE.get(error.code, 500)
        if status >= 500:
            cause = error.__cause__
            logger.warning(
                "%s %s failed: %s (%s, provider status %s)",
                request.method,
                request.url.path,
                error.code,
                type(cause).__name__,
                getattr(cause, "status_code", None),
            )
        return _error(status, error.code, str(error))

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        problems = [
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        ]
        return _error(422, "invalid_request", "; ".join(problems))

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException) -> JSONResponse:
        return _error(error.status_code, "http_error", str(error.detail), error.headers)


def create_app(
    settings: AppSettings | None = None, orchestrator: AppOrchestrator | None = None
) -> FastAPI:
    settings = settings or AppSettings.from_env()
    desk = orchestrator or build_orchestrator(settings)
    model = SupportAgentSettings.from_env().openai_model if settings.mode == "openai" else None

    app = FastAPI(title="Customer support agent", version="1.0.0", description=DESCRIPTION)
    _add_middleware(app, settings.api_token)
    _add_error_handlers(app)
    # The middleware checks the token; this only adds it to the documentation.
    protected = {"dependencies": [Depends(BEARER)]}

    # The handlers are plain functions: FastAPI runs them in threads, so a slow model does not
    # block the others. The health check does not need one of the threads.

    @app.get("/health", tags=["service"])
    async def health() -> Health:
        return Health(mode=settings.mode, model=model, llm_key_set=llm_key_is_set())

    @app.post(
        "/conversations",
        status_code=201,
        tags=["customer"],
        responses=_errors(401, 422),
        **protected,
    )
    def start_conversation(body: NewConversation) -> Conversation:
        return Conversation.from_record(desk.store.create(user_display_name=body.customer_name))

    @app.get(
        "/conversations/{conversation_id}",
        tags=["customer"],
        responses=_errors(401, 404, 422),
        **protected,
    )
    def read_conversation(conversation_id: str) -> Conversation:
        return Conversation.from_record(desk.store.get(conversation_id))

    @app.post(
        "/conversations/{conversation_id}/messages",
        tags=["customer"],
        responses=_errors(401, 404, 409, 422, 502, 503, 504),
        **protected,
    )
    def send_message(conversation_id: str, body: NewMessage) -> Reply:
        """Send a customer message and wait for the reply.

        After an error the message is not stored, so it can be sent again.
        """
        record = desk.send_user_message(conversation_id, body.text)
        return Reply(
            conversation_id=conversation_id,
            status=record.status,
            paused=record.is_paused,
            reply=None if record.pending_draft else record.messages[-1].content,
            mode=settings.mode,
        )

    @app.get("/worker/conversations", tags=["worker"], responses=_errors(401, 422), **protected)
    def list_conversations(waiting: bool = True) -> list[WorkerListItem]:
        """Conversations that wait for a support worker, or all with `waiting=false`."""
        return [
            WorkerListItem.from_record(record)
            for record in desk.store.list()
            if record.is_paused or not waiting
        ]

    @app.get(
        "/worker/conversations/{conversation_id}",
        tags=["worker"],
        responses=_errors(401, 404, 422),
        **protected,
    )
    def read_worker_conversation(conversation_id: str) -> WorkerConversation:
        return WorkerConversation.from_record(desk.store.get(conversation_id))

    @app.post(
        "/worker/conversations/{conversation_id}/instructions",
        tags=["worker"],
        responses=_errors(401, 404, 409, 422, 502, 503, 504),
        **protected,
    )
    def instruct(conversation_id: str, body: Instruction) -> WorkerConversation:
        """Tell the support agent what to write.

        The reply becomes a draft, or goes to the customer with `review_before_send=false`.
        """
        instruction = WorkerInstruction(**body.model_dump())
        return WorkerConversation.from_record(
            desk.run_worker_instruction(conversation_id, instruction, only_if_waiting=True)
        )

    @app.post(
        "/worker/conversations/{conversation_id}/draft/approve",
        tags=["worker"],
        responses=_errors(401, 404, 409, 422, 503),
        **protected,
    )
    def approve_draft(
        conversation_id: str, body: DraftApproval | None = None
    ) -> WorkerConversation:
        """Send the draft to the customer, or the edited `text` in its place."""
        body = body or DraftApproval()
        return WorkerConversation.from_record(
            desk.approve_pending_draft(
                conversation_id, body.text, expected_updated_at=body.updated_at
            )
        )

    @app.post(
        "/worker/conversations/{conversation_id}/close",
        tags=["worker"],
        responses=_errors(401, 404, 409, 422, 503),
        **protected,
    )
    def close(conversation_id: str, body: Closing | None = None) -> WorkerConversation:
        """Mark the conversation as resolved. A draft that was not approved is dropped."""
        notes = [body.note] if body and body.note else None
        return WorkerConversation.from_record(desk.mark_resolved(conversation_id, notes))

    return app
