from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
import os

from fastapi import FastAPI

from alumnx_agent.agent_factory import create_context_engineering_agent
from alumnx_agent.api import AnalyticsRepository, ChatAgent, create_app
from alumnx_agent.observability.telemetry import configure_langsmith, flush_langsmith
from alumnx_agent.security.auth import (
    BearerAuthenticator,
    OidcBearerAuthenticator,
    OidcConfig,
)
from alumnx_agent.agents.context_engineering import (
    AnalyticsRecorder,
    ContextEngineeringAgent,
    ConversationMemory,
    FeedbackRecorder,
    KnowledgeRetriever,
)
from alumnx_agent.persistence.conversation_store import PostgresConversationStore
from alumnx_agent.persistence.database import (
    DatabaseConfig,
    create_database_engine,
    create_session_factory,
)
from alumnx_agent.integrations.gemini_client import GeminiClient, GeminiClientConfig
from alumnx_agent.integrations.google_oauth import (
    GoogleAuthorizationCodeExchanger,
    GoogleOAuthConfig,
)
from alumnx_agent.knowledge.indexer import KnowledgeBaseIndexer
from alumnx_agent.integrations.jobs import AlumnxJobsMCPClient
from alumnx_agent.persistence.model_budget import PostgresMonthlyModelBudget
from alumnx_agent.rate_limiting.rate_limits import PostgresRateLimiter, RateLimitConfig
from alumnx_agent.knowledge.retrieval import PostgresKnowledgeRetriever
from alumnx_agent.knowledge.retrieval_cache import RedisEvidenceCache
from alumnx_agent.agents.resume_workflow import ResumeJobWorkflow
from alumnx_agent.agents.sentiment import SentimentEvaluator


def create_configured_app(
    *,
    retriever: KnowledgeRetriever,
    memory: ConversationMemory | None = None,
    feedback_recorder: FeedbackRecorder | None = None,
    analytics_recorder: AnalyticsRecorder | None = None,
    analytics_repository: AnalyticsRepository | None = None,
    analytics_admin_subjects: set[str] | None = None,
    analytics_admin_emails: set[str] | None = None,
    environment: Mapping[str, str] | None = None,
    allowed_origins: list[str] | None = None,
    authenticator: BearerAuthenticator | None = None,
) -> FastAPI:
    configure_langsmith(environment)
    agent: ChatAgent = create_context_engineering_agent(
        retriever=retriever,
        memory=memory,
        feedback_recorder=feedback_recorder,
        analytics_recorder=analytics_recorder,
        environment=environment,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
        try:
            yield
        finally:
            flush_langsmith()

    app = create_app(
        agent=agent,
        allowed_origins=allowed_origins,
        authenticator=authenticator,
        analytics_repository=analytics_repository,
        analytics_admin_subjects=analytics_admin_subjects,
        analytics_admin_emails=analytics_admin_emails,
        lifespan=lifespan,
    )
    return app


def create_database_backed_app(
    *,
    environment: Mapping[str, str] | None = None,
    memory: ConversationMemory | None = None,
    allowed_origins: list[str] | None = None,
) -> FastAPI:
    settings = os.environ if environment is None else environment
    configure_langsmith(settings)
    model_config = GeminiClientConfig.from_environment(settings)
    if model_config is None:
        raise RuntimeError(
            "GEMINI_FDE_TALENT_HUNT_KEY is required to configure the agent."
        )

    database_config = DatabaseConfig.from_environment(settings)
    rate_limit_config = RateLimitConfig.from_environment(settings)
    oidc_config = OidcConfig.from_environment(settings)
    if oidc_config is None:
        raise RuntimeError(
            "OIDC_ISSUER, OIDC_AUDIENCE, and OIDC_JWKS_URL are required to "
            "configure authenticated API access."
        )
    google_oauth_config = GoogleOAuthConfig.from_environment(settings)
    document_version = settings.get("ALUMNX_KB_DOCUMENT_VERSION", "").strip()
    if not document_version:
        raise RuntimeError(
            "ALUMNX_KB_DOCUMENT_VERSION is required to configure Knowledge "
            "Base retrieval."
        )
    document_id = settings.get(
        "ALUMNX_KB_DOCUMENT_ID",
        "alumnx-overview",
    ).strip()
    if not document_id:
        raise ValueError("ALUMNX_KB_DOCUMENT_ID must not be empty.")

    engine = create_database_engine(database_config)
    session_factory = create_session_factory(engine)
    rate_limiter = PostgresRateLimiter(
        session_factory=session_factory,
        config=rate_limit_config,
    )
    monthly_budget = (
        PostgresMonthlyModelBudget(
            session_factory=session_factory,
            pricing_model=model_config.model,
            input_usd_per_million_tokens=(
                model_config.input_usd_per_million_tokens
            ),
            output_usd_per_million_tokens=(
                model_config.output_usd_per_million_tokens
            ),
            monthly_budget_usd=model_config.monthly_estimated_budget_usd,
        )
        if model_config.monthly_estimated_budget_usd is not None
        else None
    )
    model_client = GeminiClient(
        model_config,
        rate_limiter=rate_limiter,
        monthly_budget=monthly_budget,
        model_requests_per_minute=rate_limit_config.model_requests_per_minute,
    )
    sentiment_evaluator = SentimentEvaluator(model_client)
    conversation_store = PostgresConversationStore(
        session_factory=session_factory,
        pricing_model=model_config.model,
        input_usd_per_million_tokens=model_config.input_usd_per_million_tokens,
        output_usd_per_million_tokens=model_config.output_usd_per_million_tokens,
    )
    mcp_endpoint = settings.get("ALUMNX_MCP_URL", "").strip()
    jobs_client = (
        AlumnxJobsMCPClient(mcp_endpoint) if mcp_endpoint else None
    )
    redis_url = settings.get("REDIS_URL", "").strip()
    retrieval_cache = (
        RedisEvidenceCache.from_url(redis_url) if redis_url else None
    )
    retriever = PostgresKnowledgeRetriever(
        session_factory=session_factory,
        embedding_client=model_client,
        document_id=document_id,
        document_version=document_version,
        cache=retrieval_cache,
    )
    agent: ChatAgent = ContextEngineeringAgent(
        retriever=retriever,
        model_client=model_client,
        memory=memory if memory is not None else conversation_store,
        job_search_client=jobs_client,
        feedback_recorder=conversation_store,
        analytics_recorder=conversation_store,
        sentiment_evaluator=sentiment_evaluator,
    )
    analytics_admin_subjects = {
        subject.strip()
        for subject in settings.get("ANALYTICS_ADMIN_SUBJECTS", "").split(",")
        if subject.strip()
    }
    if any(len(subject) > 255 for subject in analytics_admin_subjects):
        raise ValueError("Analytics admin subjects must be 255 characters or fewer.")
    analytics_admin_emails = {
        email.strip().casefold()
        for email in settings.get("ANALYTICS_ADMIN_EMAILS", "").split(",")
        if email.strip()
    }
    if any(len(email) > 320 for email in analytics_admin_emails):
        raise ValueError("Analytics admin emails must be 320 characters or fewer.")
    oidc_authenticator = OidcBearerAuthenticator(oidc_config)

    async def shutdown_services() -> None:
        try:
            flush_langsmith()
        finally:
            try:
                if retrieval_cache is not None:
                    await retrieval_cache.close()
            finally:
                await engine.dispose()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
        try:
            yield
        finally:
            await shutdown_services()

    app = create_app(
        agent=agent,
        allowed_origins=allowed_origins,
        conversation_repository=conversation_store,
        authenticator=oidc_authenticator,
        google_code_exchanger=GoogleAuthorizationCodeExchanger(
            google_oauth_config,
            oidc_authenticator,
        ),
        rate_limiter=rate_limiter,
        api_requests_per_minute=rate_limit_config.api_requests_per_minute,
        resume_workflow=(
            ResumeJobWorkflow(
                jobs_client,
                memory=conversation_store,
                analytics_recorder=conversation_store,
                sentiment_evaluator=sentiment_evaluator,
            )
            if jobs_client is not None
            else None
        ),
        analytics_repository=conversation_store,
        analytics_admin_subjects=analytics_admin_subjects,
        analytics_admin_emails=analytics_admin_emails,
        lifespan=lifespan,
    )
    app.state.database_engine = engine
    app.state.conversation_store = conversation_store
    app.state.rate_limiter = rate_limiter
    app.state.jobs_client = jobs_client
    app.state.retrieval_cache = retrieval_cache
    app.state.knowledge_indexer = KnowledgeBaseIndexer(
        session_factory=session_factory,
        embedding_client=model_client,
    )

    return app
