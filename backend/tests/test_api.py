import logging
from datetime import datetime, timezone
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from alumnx_agent.api import (
    AnalyticsDashboard,
    AnalyticsCategory,
    AnalyticsSentiment,
    ChatReply,
    ChatUsage,
    ConversationMessage,
    ConversationUsage,
    ConversationUsageStage,
    FeedbackEvent,
    RetrievalFeedbackSummary,
    RetrievalSourceFeedback,
    create_app,
)
from alumnx_agent.security.auth import AuthenticationError, UserPrincipal
from alumnx_agent.persistence.budget_types import MonthlyBudgetExceeded
from alumnx_agent.persistence.conversation_errors import ConversationOwnershipError
from alumnx_agent.integrations.google_oauth import (
    GoogleAuthorizationError,
    GoogleSignInResult,
)
from alumnx_agent.observability.telemetry import current_request_id
from alumnx_agent.rate_limiting.rate_limit_types import RateLimitDecision, RateLimitExceeded
from alumnx_agent.agents.resume_processing import MAX_RESUME_BYTES
from alumnx_agent.agents.query_router import FeedbackRating


class FakeAgent:
    def __init__(self) -> None:
        self.calls = 0

    async def reply(
        self,
        message: str,
        conversation_id: str,
        owner_id: str,
    ) -> ChatReply:
        self.calls += 1
        assert message.startswith("What programs do you offer?")
        assert owner_id == "user-1"
        return ChatReply(
            conversation_id=conversation_id,
            answer="The Knowledge Base lists the available programs.",
            sources=["kb:programs"],
            usage=ChatUsage(
                model="gemini-3.5-flash-lite",
                stage="answer_generation",
                input_tokens=100,
                output_tokens=25,
                estimated_cost_usd=0.00005,
            ),
        )


class FakeResumeWorkflow:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def recommend(
        self,
        *,
        filename: str,
        content_type: str,
        content: bytes,
        conversation_id: str,
        owner_id: str,
    ) -> str:
        self.calls.append(
            {
                "filename": filename,
                "content_type": content_type,
                "content": content,
                "conversation_id": conversation_id,
                "owner_id": owner_id,
            }
        )
        return "Top match: Python Engineer. Apply: https://alumnx.com/jobs/123"


class FakeAuthenticator:
    def __init__(
        self,
        principal: UserPrincipal = UserPrincipal(subject="user-1"),
    ) -> None:
        self.principal = principal

    async def authenticate(self, token: str) -> UserPrincipal:
        if token != "valid":
            raise AuthenticationError("Invalid bearer token.")
        return self.principal


class FakeGoogleCodeExchanger:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def exchange(self, code: str, redirect_uri: str) -> GoogleSignInResult:
        self.calls.append((code, redirect_uri))
        return GoogleSignInResult(
            id_token="verified-id-token",
            subject="google-user-1",
            display_name="Google User",
            expires_in=3600,
        )


class BlockingRateLimiter:
    async def consume(
        self,
        namespace: str,
        identity: str,
        *,
        limit: int,
        window_seconds: int,
    ) -> RateLimitDecision:
        return RateLimitDecision(
            allowed=False,
            count=limit + 1,
            retry_after_seconds=37,
        )


class FakeConversationRepository:
    def __init__(self) -> None:
        self.messages: list[ConversationMessage] | None = None
        self.owner_id: str | None = None
        self.feedback_events: list[FeedbackEvent] = []
        self.summary = ConversationUsage(
            conversation_id="00000000-0000-0000-0000-000000000001",
            input_tokens=100,
            output_tokens=25,
            estimated_cost_usd=0.00005,
            stages=[
                ConversationUsageStage(
                    model="gemini-3.5-flash-lite",
                    stage="answer_generation",
                    requests=1,
                    input_tokens=100,
                    output_tokens=25,
                    estimated_cost_usd=0.00005,
                )
            ],
        )

    async def get_conversation_usage(
        self,
        conversation_id: str,
        owner_id: str,
    ) -> ConversationUsage:
        assert owner_id == "user-1"
        return self.summary.model_copy(update={"conversation_id": conversation_id})

    async def get_conversation_messages(
        self,
        conversation_id: str,
        owner_id: str,
    ) -> list[ConversationMessage] | None:
        assert owner_id == "user-1"
        return self.messages

    async def get_conversation_owner(self, conversation_id: str) -> str | None:
        return self.owner_id

    async def conversation_exists(self, conversation_id: str) -> bool:
        return self.owner_id is not None

    async def append_feedback_event(
        self,
        conversation_id: str,
        owner_id: str,
        rating: FeedbackRating,
    ) -> FeedbackEvent | None:
        if self.owner_id is None:
            return None
        if self.owner_id != owner_id:
            raise ConversationOwnershipError("Conversation owner mismatch.")
        event = FeedbackEvent(
            id=uuid4(),
            conversation_id=UUID(conversation_id),
            rating=rating,
            source="HUMAN",
        )
        self.feedback_events.append(event)
        return event

    async def get_feedback_events(
        self,
        conversation_id: str,
        owner_id: str,
    ) -> list[FeedbackEvent] | None:
        if self.owner_id != owner_id:
            return None
        return self.feedback_events


class FakeAnalyticsRepository:
    def __init__(self) -> None:
        self.requested_days: int | None = None
        self.interactions: list[tuple[str, str, str, str]] = []

    async def get_analytics(self, days: int) -> AnalyticsDashboard:
        self.requested_days = days
        return AnalyticsDashboard(
            days=days,
            generated_at=datetime.now(timezone.utc),
            total_conversations=1,
            total_requests=2,
            total_feedback=2,
            human_feedback_count=1,
            ai_evaluated_count=1,
            input_tokens=120,
            output_tokens=30,
            estimated_cost_usd=0.0002,
            unpriced_usage_events=0,
            categories=[
                AnalyticsCategory(
                    route="knowledge_base",
                    category="programs",
                    requests=2,
                )
            ],
            sentiment_distribution=[
                AnalyticsSentiment(
                    rating="Happy",
                    source="HUMAN",
                    count=1,
                ),
                AnalyticsSentiment(
                    rating="Neutral",
                    source="AI_EVALUATED",
                    count=1,
                ),
            ],
            retrieval_feedback=RetrievalFeedbackSummary(
                attributed_events=1,
                unattributed_events=0,
                sources=[
                    RetrievalSourceFeedback(
                        source_id="kb:programs",
                        happy_count=0,
                        neutral_count=0,
                        not_happy_count=1,
                        total_count=1,
                    )
                ],
            ),
        )

    async def record_interaction_event(
        self,
        conversation_id: str,
        owner_id: str,
        route: str,
        category: str,
    ) -> None:
        self.interactions.append((conversation_id, owner_id, route, category))


def create_authenticated_app(**kwargs: object):
    return create_app(authenticator=FakeAuthenticator(), **kwargs)


AUTH_HEADERS = {"Authorization": "Bearer valid"}


def test_health_endpoint_reports_service_status() -> None:
    client = TestClient(create_app())

    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_analytics_dashboard_requires_admin_and_returns_aggregates() -> None:
    repository = FakeAnalyticsRepository()
    client = TestClient(
        create_authenticated_app(
            agent=FakeAgent(),
            analytics_repository=repository,
            analytics_admin_subjects={"user-1"},
        )
    )

    response = client.get("/api/v1/admin/analytics?days=14", headers=AUTH_HEADERS)

    assert response.status_code == 200
    assert response.json()["total_requests"] == 2
    assert response.json()["sentiment_distribution"][1]["source"] == "AI_EVALUATED"
    assert (
        response.json()["retrieval_feedback"]["sources"][0]["source_id"]
        == "kb:programs"
    )
    assert repository.requested_days == 14


def test_analytics_dashboard_allows_configured_verified_email() -> None:
    repository = FakeAnalyticsRepository()
    authenticator = FakeAuthenticator(
        UserPrincipal(
            subject="google-user-1",
            verified_email="anshdarji96@gmail.com",
        )
    )
    client = TestClient(
        create_app(
            agent=FakeAgent(),
            authenticator=authenticator,
            analytics_repository=repository,
            analytics_admin_emails={"AnshDarji96@gmail.com"},
        )
    )

    response = client.get("/api/v1/admin/analytics", headers=AUTH_HEADERS)

    assert response.status_code == 200


def test_analytics_dashboard_rejects_unverified_email_even_when_allowlisted() -> None:
    repository = FakeAnalyticsRepository()
    authenticator = FakeAuthenticator(UserPrincipal(subject="google-user-1"))
    client = TestClient(
        create_app(
            agent=FakeAgent(),
            authenticator=authenticator,
            analytics_repository=repository,
            analytics_admin_emails={"anshdarji96@gmail.com"},
        )
    )

    response = client.get("/api/v1/admin/analytics", headers=AUTH_HEADERS)

    assert response.status_code == 403


def test_analytics_dashboard_rejects_non_admin_and_unconfigured_access() -> None:
    repository = FakeAnalyticsRepository()
    denied_client = TestClient(
        create_authenticated_app(
            agent=FakeAgent(),
            analytics_repository=repository,
            analytics_admin_subjects={"another-user"},
        )
    )
    unconfigured_client = TestClient(
        create_authenticated_app(
            agent=FakeAgent(),
            analytics_repository=repository,
        )
    )

    denied = denied_client.get(
        "/api/v1/admin/analytics",
        headers=AUTH_HEADERS,
    )
    unconfigured = unconfigured_client.get(
        "/api/v1/admin/analytics",
        headers=AUTH_HEADERS,
    )

    assert denied.status_code == 403
    assert unconfigured.status_code == 503


def test_google_code_exchange_validates_origin_and_returns_verified_session() -> None:
    exchanger = FakeGoogleCodeExchanger()
    client = TestClient(create_app(google_code_exchanger=exchanger))

    response = client.post(
        "/api/v1/auth/google/exchange",
        json={"code": "authorization-code-123"},
        headers={
            "Origin": "http://localhost:3000",
            "X-Requested-With": "XmlHttpRequest",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "id_token": "verified-id-token",
        "subject": "google-user-1",
        "display_name": "Google User",
        "expires_in": 3600,
    }
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers["Pragma"] == "no-cache"
    assert exchanger.calls == [
        ("authorization-code-123", "http://localhost:3000")
    ]


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "http://localhost:3000"},
        {
            "Origin": "https://attacker.example",
            "X-Requested-With": "XmlHttpRequest",
        },
    ],
)
def test_google_code_exchange_rejects_untrusted_browser_requests(
    headers: dict[str, str],
) -> None:
    exchanger = FakeGoogleCodeExchanger()
    client = TestClient(create_app(google_code_exchanger=exchanger))

    response = client.post(
        "/api/v1/auth/google/exchange",
        json={"code": "authorization-code-123"},
        headers=headers,
    )

    assert response.status_code == 403
    assert exchanger.calls == []


def test_google_code_exchange_is_rate_limited() -> None:
    exchanger = FakeGoogleCodeExchanger()
    client = TestClient(
        create_app(
            google_code_exchanger=exchanger,
            rate_limiter=BlockingRateLimiter(),
        )
    )

    response = client.post(
        "/api/v1/auth/google/exchange",
        json={"code": "authorization-code-123"},
        headers={
            "Origin": "http://localhost:3000",
            "X-Requested-With": "XmlHttpRequest",
        },
    )

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "37"
    assert exchanger.calls == []


def test_google_code_exchange_returns_only_allowlisted_provider_error_code() -> None:
    class RejectingExchanger:
        async def exchange(self, code: str, redirect_uri: str) -> GoogleSignInResult:
            raise GoogleAuthorizationError("invalid_grant")

    client = TestClient(create_app(google_code_exchanger=RejectingExchanger()))

    response = client.post(
        "/api/v1/auth/google/exchange",
        json={"code": "authorization-code-123"},
        headers={
            "Origin": "http://localhost:3000",
            "X-Requested-With": "XmlHttpRequest",
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == (
        "Google rejected the sign-in request (invalid_grant)."
    )


def test_chat_uses_agent_and_returns_grounding_sources() -> None:
    client = TestClient(create_authenticated_app(agent=FakeAgent()))

    response = client.post(
        "/api/v1/chat",
        json={"message": "What programs do you offer?"},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "The Knowledge Base lists the available programs."
    assert payload["sources"] == ["kb:programs"]
    assert payload["usage"]["input_tokens"] == 100
    assert payload["usage"]["stage"] == "answer_generation"
    assert payload["conversation_id"]
    assert payload["conversation_usage"] is None


def test_chat_returns_conversation_totals() -> None:
    repository = FakeConversationRepository()
    client = TestClient(
        create_authenticated_app(agent=FakeAgent(), conversation_repository=repository)
    )

    response = client.post(
        "/api/v1/chat",
        json={"message": "What programs do you offer?"},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["conversation_usage"]["input_tokens"] == 100
    assert payload["conversation_usage"]["output_tokens"] == 25
    assert payload["conversation_usage"]["stages"][0]["stage"] == "answer_generation"


def test_chat_without_model_usage_still_returns_existing_conversation_totals() -> None:
    class NoUsageAgent:
        async def reply(
            self,
            message: str,
            conversation_id: str,
            owner_id: str,
        ) -> ChatReply:
            assert owner_id == "user-1"
            return ChatReply(
                conversation_id=conversation_id,
                answer="I couldn't find that information in the KB.",
                usage=None,
            )

    repository = FakeConversationRepository()
    client = TestClient(
        create_authenticated_app(agent=NoUsageAgent(), conversation_repository=repository)
    )

    response = client.post(
        "/api/v1/chat",
        json={"message": "Not in the KB"},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert response.json()["conversation_usage"]["input_tokens"] == 100


def test_conversation_history_returns_saved_messages_and_usage() -> None:
    conversation_id = "00000000-0000-0000-0000-000000000001"
    repository = FakeConversationRepository()
    repository.owner_id = "user-1"
    repository.messages = [
        ConversationMessage(role="user", content="Tell me about Alumnx."),
        ConversationMessage(
            role="assistant",
            content="Alumnx runs programs [kb:programs].",
            sources=["kb:programs"],
            usage=ChatUsage(
                model="gemini-3.5-flash-lite",
                stage="answer_generation",
                input_tokens=100,
                output_tokens=25,
                estimated_cost_usd=0.00005,
            ),
        ),
    ]
    client = TestClient(
        create_authenticated_app(agent=FakeAgent(), conversation_repository=repository)
    )

    response = client.get(
        f"/api/v1/conversations/{conversation_id}",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["conversation_id"] == conversation_id
    assert [message["role"] for message in payload["messages"]] == [
        "user",
        "assistant",
    ]
    assert payload["messages"][1]["sources"] == ["kb:programs"]
    assert payload["messages"][1]["usage"]["input_tokens"] == 100
    assert payload["feedback_events"] == []


def test_feedback_endpoint_appends_human_rating() -> None:
    conversation_id = "00000000-0000-0000-0000-000000000001"
    repository = FakeConversationRepository()
    repository.owner_id = "user-1"
    client = TestClient(
        create_authenticated_app(
            agent=FakeAgent(),
            conversation_repository=repository,
        )
    )

    response = client.post(
        f"/api/v1/conversations/{conversation_id}/feedback",
        json={"rating": "Not happy"},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 201
    assert response.json()["conversation_id"] == conversation_id
    assert response.json()["rating"] == "Not happy"
    assert response.json()["source"] == "HUMAN"
    assert repository.feedback_events == [
        FeedbackEvent(
            id=UUID(response.json()["id"]),
            conversation_id=UUID(conversation_id),
            rating="Not happy",
            source="HUMAN",
        )
    ]


def test_conversation_history_includes_feedback_events() -> None:
    conversation_id = "00000000-0000-0000-0000-000000000001"
    repository = FakeConversationRepository()
    repository.owner_id = "user-1"
    repository.messages = [ConversationMessage(role="user", content="Hello")]
    repository.feedback_events = [
        FeedbackEvent(
            id=UUID("00000000-0000-0000-0000-000000000002"),
            conversation_id=UUID(conversation_id),
            rating="Happy",
            source="HUMAN",
        )
    ]
    client = TestClient(
        create_authenticated_app(
            agent=FakeAgent(),
            conversation_repository=repository,
        )
    )

    response = client.get(
        f"/api/v1/conversations/{conversation_id}",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert response.json()["feedback_events"][0]["rating"] == "Happy"
    assert response.json()["feedback_events"][0]["source"] == "HUMAN"


def test_feedback_endpoint_rejects_foreign_or_missing_conversations() -> None:
    repository = FakeConversationRepository()
    repository.owner_id = "other-user"
    client = TestClient(
        create_authenticated_app(
            agent=FakeAgent(),
            conversation_repository=repository,
        )
    )

    response = client.post(
        "/api/v1/conversations/00000000-0000-0000-0000-000000000001/feedback",
        json={"rating": "Happy"},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 404
    assert repository.feedback_events == []


def test_feedback_endpoint_requires_a_persistent_repository() -> None:
    client = TestClient(create_authenticated_app(agent=FakeAgent()))

    response = client.post(
        "/api/v1/conversations/00000000-0000-0000-0000-000000000001/feedback",
        json={"rating": "Neutral"},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 503


def test_feedback_endpoint_rejects_unknown_rating() -> None:
    repository = FakeConversationRepository()
    repository.owner_id = "user-1"
    client = TestClient(
        create_authenticated_app(
            agent=FakeAgent(),
            conversation_repository=repository,
        )
    )

    response = client.post(
        "/api/v1/conversations/00000000-0000-0000-0000-000000000001/feedback",
        json={"rating": "Amazing"},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 422
    assert repository.feedback_events == []


def test_conversation_history_is_unavailable_without_repository() -> None:
    client = TestClient(create_authenticated_app(agent=FakeAgent()))

    response = client.get(
        "/api/v1/conversations/00000000-0000-0000-0000-000000000001",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 503


def test_conversation_history_returns_not_found_for_unknown_id() -> None:
    client = TestClient(
        create_authenticated_app(
            agent=FakeAgent(),
            conversation_repository=FakeConversationRepository(),
        )
    )

    response = client.get(
        "/api/v1/conversations/00000000-0000-0000-0000-000000000001",
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 404


def test_chat_rejects_non_uuid_conversation_id() -> None:
    client = TestClient(create_authenticated_app(agent=FakeAgent()))

    response = client.post(
        "/api/v1/chat",
        json={
            "message": "What programs do you offer?",
            "conversation_id": "not-a-uuid",
        },
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 422


def test_chat_requires_a_valid_oidc_bearer_token() -> None:
    client = TestClient(create_app(agent=FakeAgent(), authenticator=FakeAuthenticator()))

    missing_token = client.post(
        "/api/v1/chat",
        json={"message": "What programs do you offer?"},
    )
    invalid_token = client.post(
        "/api/v1/chat",
        json={"message": "What programs do you offer?"},
        headers={"Authorization": "Bearer invalid"},
    )

    assert missing_token.status_code == 401
    assert invalid_token.status_code == 401


def test_resume_upload_uses_bounded_raw_body_and_authenticated_owner() -> None:
    workflow = FakeResumeWorkflow()
    client = TestClient(
        create_authenticated_app(
            agent=FakeAgent(),
            resume_workflow=workflow,
        )
    )
    content = b"%PDF-1.7 synthetic content"
    conversation_id = str(uuid4())

    response = client.post(
        f"/api/v1/resume/recommendations?conversation_id={conversation_id}",
        content=content,
        headers={
            **AUTH_HEADERS,
            "Content-Type": "application/pdf",
            "X-Resume-Filename": "my%20resume.pdf",
        },
    )

    assert response.status_code == 200
    assert response.json()["conversation_id"] == conversation_id
    assert "Python Engineer" in response.json()["answer"]
    assert workflow.calls == [
        {
            "filename": "my resume.pdf",
            "content_type": "application/pdf",
            "content": content,
            "conversation_id": conversation_id,
            "owner_id": "user-1",
        }
    ]


def test_resume_upload_rejects_oversized_content_before_workflow() -> None:
    workflow = FakeResumeWorkflow()
    client = TestClient(
        create_authenticated_app(
            agent=FakeAgent(),
            resume_workflow=workflow,
        )
    )

    response = client.post(
        "/api/v1/resume/recommendations",
        content=b"x" * (MAX_RESUME_BYTES + 1),
        headers={
            **AUTH_HEADERS,
            "Content-Type": "application/pdf",
            "X-Resume-Filename": "resume.pdf",
        },
    )

    assert response.status_code == 413
    assert workflow.calls == []


def test_resume_upload_does_not_allow_foreign_conversation() -> None:
    workflow = FakeResumeWorkflow()
    repository = FakeConversationRepository()
    repository.owner_id = "other-user"
    client = TestClient(
        create_authenticated_app(
            agent=FakeAgent(),
            conversation_repository=repository,
            resume_workflow=workflow,
        )
    )

    response = client.post(
        "/api/v1/resume/recommendations"
        "?conversation_id=00000000-0000-0000-0000-000000000001",
        content=b"%PDF-1.7 content",
        headers={
            **AUTH_HEADERS,
            "Content-Type": "application/pdf",
            "X-Resume-Filename": "resume.pdf",
        },
    )

    assert response.status_code == 404
    assert workflow.calls == []


def test_chat_hides_conversation_owned_by_another_user() -> None:
    agent = FakeAgent()
    repository = FakeConversationRepository()
    repository.owner_id = "other-user"
    client = TestClient(
        create_authenticated_app(agent=agent, conversation_repository=repository)
    )

    response = client.post(
        "/api/v1/chat",
        json={
            "message": "What programs do you offer?",
            "conversation_id": "00000000-0000-0000-0000-000000000001",
        },
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 404
    assert agent.calls == 0


def test_api_user_rate_limit_is_checked_before_agent_execution() -> None:
    agent = FakeAgent()
    client = TestClient(
        create_authenticated_app(
            agent=agent,
            rate_limiter=BlockingRateLimiter(),
        )
    )

    response = client.post(
        "/api/v1/chat",
        json={"message": "What programs do you offer?"},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 429
    assert response.headers["retry-after"] == "37"
    assert agent.calls == 0


def test_shared_model_rate_limit_is_returned_as_retryable_api_error() -> None:
    class LimitedAgent:
        async def reply(
            self,
            message: str,
            conversation_id: str,
            owner_id: str,
        ) -> ChatReply:
            raise RateLimitExceeded(19)

    client = TestClient(create_authenticated_app(agent=LimitedAgent()))

    response = client.post(
        "/api/v1/chat",
        json={"message": "What programs do you offer?"},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 429
    assert response.headers["retry-after"] == "19"


def test_monthly_model_budget_is_returned_as_retryable_api_error() -> None:
    class BudgetLimitedAgent:
        async def reply(
            self,
            message: str,
            conversation_id: str,
            owner_id: str,
        ) -> ChatReply:
            raise MonthlyBudgetExceeded(3600)

    client = TestClient(create_authenticated_app(agent=BudgetLimitedAgent()))

    response = client.post(
        "/api/v1/chat",
        json={"message": "What programs do you offer?"},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 429
    assert response.headers["retry-after"] == "3600"
    assert "estimated monthly" in response.json()["detail"]


def test_chat_generates_request_id_and_does_not_log_request_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="alumnx_agent.http")
    client = TestClient(create_authenticated_app(agent=FakeAgent()))

    response = client.post(
        "/api/v1/chat",
        json={"message": "What programs do you offer? Sensitive example"},
        headers={**AUTH_HEADERS, "X-Request-ID": "caller-controlled"},
    )

    assert response.status_code == 200
    request_id = response.headers["x-request-id"]
    assert UUID(request_id)
    assert request_id != "caller-controlled"
    assert all(
        "Sensitive example" not in record.message
        and "valid" not in record.message
        for record in caplog.records
    )
    assert any("http_request" in record.message for record in caplog.records)


def test_request_id_is_available_inside_the_agent_for_usage_correlation() -> None:
    class TracedAgent:
        request_id: str | None = None

        async def reply(
            self,
            message: str,
            conversation_id: str,
            owner_id: str,
        ) -> ChatReply:
            self.request_id = current_request_id()
            return ChatReply(conversation_id=conversation_id, answer="No evidence.")

    agent = TracedAgent()
    client = TestClient(create_authenticated_app(agent=agent))

    response = client.post(
        "/api/v1/chat",
        json={"message": "What programs do you offer?"},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 200
    assert agent.request_id == response.headers["x-request-id"]


def test_unexpected_error_is_sanitized_and_correlated(caplog: pytest.LogCaptureFixture) -> None:
    class ExplodingAgent:
        async def reply(
            self,
            message: str,
            conversation_id: str,
            owner_id: str,
        ) -> ChatReply:
            raise RuntimeError("private provider response")

    caplog.set_level(logging.ERROR, logger="alumnx_agent.errors")
    client = TestClient(
        create_authenticated_app(agent=ExplodingAgent()),
        raise_server_exceptions=False,
    )

    response = client.post(
        "/api/v1/chat",
        json={"message": "What programs do you offer?"},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "An unexpected error occurred."
    assert "private provider response" not in response.text
    assert response.json()["request_id"] == response.headers["x-request-id"]
    assert any("RuntimeError" in record.message for record in caplog.records)


def test_chat_rejects_blank_messages() -> None:
    client = TestClient(create_authenticated_app(agent=FakeAgent()))

    response = client.post(
        "/api/v1/chat",
        json={"message": "   "},
        headers=AUTH_HEADERS,
    )

    assert response.status_code == 422


def test_chat_fails_explicitly_when_agent_is_not_configured() -> None:
    client = TestClient(create_app())

    response = client.post(
        "/api/v1/chat",
        json={"message": "What programs do you offer?"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "The agent is not configured."
