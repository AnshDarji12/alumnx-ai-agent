from collections.abc import Callable
from datetime import date, datetime
import json
import logging
from time import perf_counter
from typing import AsyncContextManager, Literal, Protocol
from urllib.parse import unquote
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.responses import JSONResponse

from alumnx_agent.security.auth import (
    AuthenticationError,
    BearerAuthenticator,
    IdentityProviderUnavailable,
    UserPrincipal,
)
from alumnx_agent.persistence.conversation_errors import ConversationOwnershipError
from alumnx_agent.integrations.gemini_client import GeminiClientError
from alumnx_agent.integrations.google_oauth import (
    AuthorizationCodeExchanger,
    GoogleAuthorizationError,
    GoogleProviderUnavailable,
)
from alumnx_agent.integrations.jobs import JobSearchError
from alumnx_agent.observability.telemetry import RequestContextMiddleware
from alumnx_agent.observability.telemetry import (
    AgentEvent,
    current_request_id,
    emit_agent_event,
)
from alumnx_agent.agents.query_router import FeedbackRating
from alumnx_agent.persistence.budget_types import MonthlyBudgetExceeded
from alumnx_agent.rate_limiting.rate_limit_types import RateLimitExceeded, SharedRateLimiter
from alumnx_agent.agents.resume_processing import MAX_RESUME_BYTES, ResumeValidationError

_error_logger = logging.getLogger("alumnx_agent.errors")


class ChatUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    stage: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)


class ConversationUsageStage(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    stage: str
    requests: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)


class ConversationUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    conversation_id: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)
    stages: list[ConversationUsageStage] = Field(default_factory=list)


class FeedbackEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    conversation_id: UUID
    rating: FeedbackRating
    source: Literal["HUMAN", "AI_EVALUATED"]
    created_at: datetime | None = None


class ChatReply(BaseModel):
    model_config = ConfigDict(frozen=True)

    conversation_id: str
    answer: str
    sources: list[str] = Field(default_factory=list)
    usage: ChatUsage | None = None
    conversation_usage: ConversationUsage | None = None
    feedback_event: FeedbackEvent | None = None


class ConversationMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant"]
    content: str
    sources: list[str] = Field(default_factory=list)
    usage: ChatUsage | None = None
    created_at: datetime | None = None


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    rating: FeedbackRating


class ConversationHistory(BaseModel):
    model_config = ConfigDict(frozen=True)

    conversation_id: str
    messages: list[ConversationMessage]
    usage: ConversationUsage
    feedback_events: list[FeedbackEvent] = Field(default_factory=list)


class AnalyticsCategory(BaseModel):
    route: str
    category: str
    requests: int = Field(ge=0)


class AnalyticsSentiment(BaseModel):
    rating: FeedbackRating
    source: Literal["HUMAN", "AI_EVALUATED"]
    count: int = Field(ge=0)


class RetrievalSourceFeedback(BaseModel):
    source_id: str
    happy_count: int = Field(ge=0)
    neutral_count: int = Field(ge=0)
    not_happy_count: int = Field(ge=0)
    total_count: int = Field(ge=0)


class RetrievalFeedbackSummary(BaseModel):
    attributed_events: int = Field(ge=0)
    unattributed_events: int = Field(ge=0)
    sources: list[RetrievalSourceFeedback] = Field(default_factory=list)


class AnalyticsDailySummary(BaseModel):
    day: date
    requests: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)


class AnalyticsConversation(BaseModel):
    conversation_id: str
    first_seen_at: datetime
    last_seen_at: datetime
    requests: int = Field(ge=0)
    categories: list[str] = Field(default_factory=list)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)
    latest_sentiment: FeedbackRating | None = None
    latest_sentiment_source: Literal["HUMAN", "AI_EVALUATED"] | None = None


class AnalyticsDashboard(BaseModel):
    days: int = Field(ge=1, le=90)
    generated_at: datetime
    total_conversations: int = Field(ge=0)
    total_requests: int = Field(ge=0)
    total_feedback: int = Field(ge=0)
    human_feedback_count: int = Field(ge=0)
    ai_evaluated_count: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)
    unpriced_usage_events: int = Field(ge=0)
    categories: list[AnalyticsCategory] = Field(default_factory=list)
    sentiment_distribution: list[AnalyticsSentiment] = Field(default_factory=list)
    retrieval_feedback: RetrievalFeedbackSummary = Field(
        default_factory=RetrievalFeedbackSummary
    )
    daily: list[AnalyticsDailySummary] = Field(default_factory=list)
    conversations: list[AnalyticsConversation] = Field(default_factory=list)


class ChatAgent(Protocol):
    async def reply(
        self,
        message: str,
        conversation_id: str,
        owner_id: str,
    ) -> ChatReply: ...


class ResumeWorkflow(Protocol):
    async def recommend(
        self,
        *,
        filename: str,
        content_type: str,
        content: bytes,
        conversation_id: str,
        owner_id: str,
    ) -> str: ...


class ConversationRepository(Protocol):
    async def get_conversation_usage(
        self,
        conversation_id: str,
        owner_id: str,
    ) -> ConversationUsage: ...

    async def get_conversation_messages(
        self,
        conversation_id: str,
        owner_id: str,
    ) -> list[ConversationMessage] | None: ...

    async def get_conversation_owner(self, conversation_id: str) -> str | None: ...

    async def conversation_exists(self, conversation_id: str) -> bool: ...

    async def append_feedback_event(
        self,
        conversation_id: str,
        owner_id: str,
        rating: FeedbackRating,
    ) -> FeedbackEvent | None: ...

    async def get_feedback_events(
        self,
        conversation_id: str,
        owner_id: str,
    ) -> list[FeedbackEvent] | None: ...


class AnalyticsRepository(Protocol):
    async def get_analytics(self, days: int) -> AnalyticsDashboard: ...

    async def record_interaction_event(
        self,
        conversation_id: str,
        owner_id: str,
        route: str,
        category: str,
    ) -> None: ...


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: UUID | None = None

    @field_validator("message")
    @classmethod
    def message_must_contain_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message must contain non-whitespace text.")
        return value


class GoogleCodeExchangeRequest(BaseModel):
    code: str = Field(min_length=8, max_length=4096)

    @field_validator("code")
    @classmethod
    def code_must_contain_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Authorization code must not be empty.")
        return value


class GoogleCodeExchangeResponse(BaseModel):
    id_token: str
    subject: str
    display_name: str | None
    expires_in: int = Field(gt=0)


def create_app(
    agent: ChatAgent | None = None,
    allowed_origins: list[str] | None = None,
    conversation_repository: ConversationRepository | None = None,
    authenticator: BearerAuthenticator | None = None,
    google_code_exchanger: AuthorizationCodeExchanger | None = None,
    rate_limiter: SharedRateLimiter | None = None,
    api_requests_per_minute: int = 20,
    resume_workflow: ResumeWorkflow | None = None,
    analytics_repository: AnalyticsRepository | None = None,
    analytics_admin_subjects: set[str] | None = None,
    analytics_admin_emails: set[str] | None = None,
    lifespan: Callable[[FastAPI], AsyncContextManager[None]] | None = None,
) -> FastAPI:
    if api_requests_per_minute < 1:
        raise ValueError("API requests per minute must be positive.")
    app = FastAPI(
        title="Alumnx AI Agent API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.agent = agent
    app.state.conversation_repository = conversation_repository
    app.state.authenticator = authenticator
    app.state.google_code_exchanger = google_code_exchanger
    app.state.rate_limiter = rate_limiter
    app.state.api_requests_per_minute = api_requests_per_minute
    app.state.resume_workflow = resume_workflow
    app.state.analytics_repository = analytics_repository
    app.state.analytics_admin_subjects = analytics_admin_subjects or set()
    app.state.analytics_admin_emails = {
        email.strip().casefold()
        for email in (analytics_admin_emails or set())
        if email.strip()
    }
    app.state.allowed_origins = allowed_origins or [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    bearer_scheme = HTTPBearer(auto_error=False)
    app.add_middleware(RequestContextMiddleware)

    async def require_principal(
        credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    ) -> UserPrincipal:
        if app.state.agent is None:
            raise HTTPException(
                status_code=503,
                detail="The agent is not configured.",
            )
        configured_authenticator: BearerAuthenticator | None = app.state.authenticator
        if configured_authenticator is None:
            raise HTTPException(
                status_code=503,
                detail="Authentication is not configured.",
            )
        if credentials is None or credentials.scheme.lower() != "bearer":
            raise HTTPException(
                status_code=401,
                detail="A valid bearer token is required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        try:
            principal = await configured_authenticator.authenticate(
                credentials.credentials
            )
        except AuthenticationError as error:
            raise HTTPException(
                status_code=401,
                detail="The bearer token is invalid.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from error
        except IdentityProviderUnavailable as error:
            raise HTTPException(
                status_code=503,
                detail="The identity provider is temporarily unavailable.",
            ) from error
        limiter: SharedRateLimiter | None = app.state.rate_limiter
        if limiter is not None:
            decision = await limiter.consume(
                "api_user",
                principal.subject,
                limit=app.state.api_requests_per_minute,
                window_seconds=60,
            )
            if not decision.allowed:
                raise HTTPException(
                    status_code=429,
                    detail="The API request limit was reached.",
                    headers={"Retry-After": str(decision.retry_after_seconds)},
                )
        return principal

    async def require_analytics_admin(
        principal: UserPrincipal = Depends(require_principal),
    ) -> UserPrincipal:
        if (
            not app.state.analytics_admin_subjects
            and not app.state.analytics_admin_emails
        ):
            raise HTTPException(
                status_code=503,
                detail="Analytics dashboard access is not configured.",
            )
        if (
            principal.subject not in app.state.analytics_admin_subjects
            and principal.verified_email not in app.state.analytics_admin_emails
        ):
            raise HTTPException(
                status_code=403,
                detail="Analytics dashboard access is not allowed.",
            )
        if app.state.analytics_repository is None:
            raise HTTPException(
                status_code=503,
                detail="Analytics data is not configured.",
            )
        return principal

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app.state.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=[
            "Content-Type",
            "Authorization",
            "X-Request-ID",
            "X-Resume-Filename",
            "X-Requested-With",
        ],
        expose_headers=["X-Request-ID"],
    )

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, error: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        if request_id is None:
            request_id = current_request_id()
        _error_logger.error(
            json.dumps(
                {
                    "event": "unhandled_api_error",
                    "request_id": request_id,
                    "error_type": type(error).__name__,
                },
                separators=(",", ":"),
                sort_keys=True,
            )
        )
        return JSONResponse(
            status_code=500,
            headers={"X-Request-ID": request_id} if request_id else None,
            content={
                "detail": "An unexpected error occurred.",
                "request_id": request_id,
            },
        )

    @app.get("/healthz")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/api/v1/auth/google/exchange",
        response_model=GoogleCodeExchangeResponse,
    )
    async def exchange_google_code(
        exchange_request: GoogleCodeExchangeRequest,
        request: Request,
        response: Response,
    ) -> GoogleCodeExchangeResponse:
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"
        exchanger: AuthorizationCodeExchanger | None = (
            app.state.google_code_exchanger
        )
        if exchanger is None:
            raise HTTPException(
                status_code=503,
                detail="Google sign-in is not configured.",
            )
        origin = request.headers.get("origin")
        if (
            request.headers.get("x-requested-with") != "XmlHttpRequest"
            or not isinstance(origin, str)
            or origin not in app.state.allowed_origins
        ):
            raise HTTPException(
                status_code=403,
                detail="The Google sign-in request origin is not allowed.",
            )
        limiter: SharedRateLimiter | None = app.state.rate_limiter
        if limiter is not None:
            client_host = request.client.host if request.client else "unknown"
            decision = await limiter.consume(
                "google_oauth_exchange_ip",
                client_host,
                limit=10,
                window_seconds=60,
            )
            if not decision.allowed:
                raise HTTPException(
                    status_code=429,
                    detail="The Google sign-in request limit was reached.",
                    headers={"Retry-After": str(decision.retry_after_seconds)},
                )
        try:
            result = await exchanger.exchange(
                exchange_request.code,
                origin,
            )
        except GoogleAuthorizationError as error:
            raise HTTPException(
                status_code=401,
                detail=f"Google rejected the sign-in request ({error.code}).",
            ) from error
        except GoogleProviderUnavailable as error:
            raise HTTPException(
                status_code=503,
                detail="Google sign-in is temporarily unavailable.",
            ) from error
        return GoogleCodeExchangeResponse(
            id_token=result.id_token,
            subject=result.subject,
            display_name=result.display_name,
            expires_in=result.expires_in,
        )

    @app.post("/api/v1/chat", response_model=ChatReply)
    async def chat(
        request: ChatRequest,
        principal: UserPrincipal = Depends(require_principal),
    ) -> ChatReply:
        configured_agent: ChatAgent | None = app.state.agent
        if configured_agent is None:
            raise HTTPException(status_code=503, detail="The agent is not configured.")
        conversation_id = str(request.conversation_id or uuid4())
        repository: ConversationRepository | None = app.state.conversation_repository
        if request.conversation_id is not None and repository is not None:
            if await repository.conversation_exists(conversation_id):
                owner_id = await repository.get_conversation_owner(conversation_id)
                if owner_id != principal.subject:
                    raise HTTPException(status_code=404, detail="Conversation not found.")
        try:
            reply = await configured_agent.reply(
                request.message,
                conversation_id,
                principal.subject,
            )
        except ConversationOwnershipError as error:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            ) from error
        except RateLimitExceeded as error:
            raise HTTPException(
                status_code=429,
                detail="The shared model request limit was reached.",
                headers={"Retry-After": str(error.retry_after_seconds)},
            ) from error
        except MonthlyBudgetExceeded as error:
            raise HTTPException(
                status_code=429,
                detail=(
                    "The estimated monthly model-cost budget was reached. "
                    "Check the provider usage meter before changing the limit."
                ),
                headers={"Retry-After": str(error.retry_after_seconds)},
            ) from error
        except GeminiClientError as error:
            raise HTTPException(
                status_code=502,
                detail=str(error),
            ) from error
        except JobSearchError as error:
            raise HTTPException(
                status_code=502,
                detail=str(error),
            ) from error
        if repository is None:
            return reply
        usage = await repository.get_conversation_usage(
            reply.conversation_id,
            principal.subject,
        )
        return reply.model_copy(update={"conversation_usage": usage})

    @app.post("/api/v1/resume/recommendations", response_model=ChatReply)
    async def resume_recommendations(
        request: Request,
        conversation_id: UUID | None = Query(default=None),
        principal: UserPrincipal = Depends(require_principal),
    ) -> ChatReply:
        workflow: ResumeWorkflow | None = app.state.resume_workflow
        if workflow is None:
            raise HTTPException(
                status_code=503,
                detail="Resume-based job search is not configured.",
            )

        conversation_id_text = str(conversation_id or uuid4())
        repository: ConversationRepository | None = app.state.conversation_repository
        if conversation_id is not None and repository is not None:
            if await repository.conversation_exists(conversation_id_text):
                owner_id = await repository.get_conversation_owner(
                    conversation_id_text
                )
                if owner_id != principal.subject:
                    raise HTTPException(
                        status_code=404,
                        detail="Conversation not found.",
                    )

        filename_header = request.headers.get("x-resume-filename")
        if not filename_header:
            raise HTTPException(
                status_code=400,
                detail="The resume filename header is required.",
            )
        filename = unquote(filename_header, errors="replace")
        content_type = request.headers.get("content-type", "").partition(";")[0]
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError as error:
                raise HTTPException(
                    status_code=400,
                    detail="The upload content length is invalid.",
                ) from error
            if declared_size > MAX_RESUME_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Resume files must be 5 MB or smaller.",
                )

        chunks: list[bytes] = []
        total_size = 0
        async for chunk in request.stream():
            total_size += len(chunk)
            if total_size > MAX_RESUME_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Resume files must be 5 MB or smaller.",
                )
            chunks.append(chunk)
        content = b"".join(chunks)
        if not content:
            raise HTTPException(status_code=422, detail="The uploaded resume is empty.")

        try:
            answer = await workflow.recommend(
                filename=filename,
                content_type=content_type,
                content=content,
                conversation_id=conversation_id_text,
                owner_id=principal.subject,
            )
        except ResumeValidationError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except JobSearchError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error

        reply = ChatReply(
            conversation_id=conversation_id_text,
            answer=answer,
            sources=[],
            usage=None,
        )
        if repository is None:
            return reply
        usage = await repository.get_conversation_usage(
            conversation_id_text,
            principal.subject,
        )
        return reply.model_copy(update={"conversation_usage": usage})

    @app.get(
        "/api/v1/admin/analytics",
        response_model=AnalyticsDashboard,
    )
    async def analytics_dashboard(
        days: int = Query(default=30, ge=1, le=90),
        _: UserPrincipal = Depends(require_analytics_admin),
    ) -> AnalyticsDashboard:
        repository: AnalyticsRepository = app.state.analytics_repository
        return await repository.get_analytics(days)

    @app.get(
        "/api/v1/conversations/{conversation_id}",
        response_model=ConversationHistory,
    )
    async def conversation_history(
        conversation_id: UUID,
        principal: UserPrincipal = Depends(require_principal),
    ) -> ConversationHistory:
        repository: ConversationRepository | None = app.state.conversation_repository
        if repository is None:
            raise HTTPException(
                status_code=503,
                detail="Conversation persistence is not configured.",
            )
        conversation_id_text = str(conversation_id)
        messages = await repository.get_conversation_messages(
            conversation_id_text,
            principal.subject,
        )
        if messages is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        usage = await repository.get_conversation_usage(
            conversation_id_text,
            principal.subject,
        )
        feedback_events = await repository.get_feedback_events(
            conversation_id_text,
            principal.subject,
        )
        if feedback_events is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return ConversationHistory(
            conversation_id=conversation_id_text,
            messages=messages,
            usage=usage,
            feedback_events=feedback_events,
        )

    @app.post(
        "/api/v1/conversations/{conversation_id}/feedback",
        response_model=FeedbackEvent,
        status_code=201,
    )
    async def record_conversation_feedback(
        conversation_id: UUID,
        request: FeedbackRequest,
        principal: UserPrincipal = Depends(require_principal),
    ) -> FeedbackEvent:
        repository: ConversationRepository | None = app.state.conversation_repository
        if repository is None:
            raise HTTPException(
                status_code=503,
                detail="Feedback persistence is not configured.",
            )
        started = perf_counter()
        try:
            event = await repository.append_feedback_event(
                str(conversation_id),
                principal.subject,
                request.rating,
            )
        except ConversationOwnershipError as error:
            raise HTTPException(status_code=404, detail="Conversation not found.") from error
        if event is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        emit_agent_event(
            AgentEvent(
                stage="feedback_persistence",
                outcome="success",
                route="feedback",
                category="feedback",
                duration_ms=round((perf_counter() - started) * 1000, 2),
                conversation_id=conversation_id,
            )
        )
        return event

    return app
