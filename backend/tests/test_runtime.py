import pytest
from fastapi.testclient import TestClient

from alumnx_agent import runtime
from alumnx_agent.agents.context_engineering import ContextEngineeringAgent
from alumnx_agent.persistence.conversation_store import PostgresConversationStore


DATABASE_URL = "postgresql://test:test@alumnx-dev.railway.app:5432/alumnx"
ENVIRONMENT = {
    "DATABASE_URL": DATABASE_URL,
    "GEMINI_FDE_TALENT_HUNT_KEY": "test-key",
    "ALUMNX_KB_DOCUMENT_VERSION": "test-version",
    "OIDC_ISSUER": "https://identity.example.test/",
    "OIDC_AUDIENCE": "alumnx-api",
    "OIDC_JWKS_URL": "https://identity.example.test/.well-known/jwks.json",
    "GOOGLE_OIDC_CLIENT_SECRET": "test-client-secret",
    "RATE_LIMIT_HMAC_KEY": "test-rate-limit-secret-" * 2,
}


class FakeEngine:
    def __init__(self) -> None:
        self.disposed = False

    async def dispose(self) -> None:
        self.disposed = True


class FakeRetrievalCache:
    def __init__(self) -> None:
        self.closed = False

    async def close(self) -> None:
        self.closed = True


class FakeModelClient:
    def __init__(
        self,
        config: object,
        *,
        rate_limiter: object,
        monthly_budget: object | None = None,
        model_requests_per_minute: int,
    ) -> None:
        self.config = config
        self.rate_limiter = rate_limiter
        self.monthly_budget = monthly_budget
        self.model_requests_per_minute = model_requests_per_minute


def test_database_backed_factory_composes_and_closes_remote_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = FakeEngine()
    session_factory = object()
    monkeypatch.setattr(runtime, "GeminiClient", FakeModelClient)
    monkeypatch.setattr(runtime, "create_database_engine", lambda config: engine)
    monkeypatch.setattr(
        runtime,
        "create_session_factory",
        lambda configured_engine: session_factory,
    )

    app = runtime.create_database_backed_app(environment=ENVIRONMENT)

    assert isinstance(app.state.agent, ContextEngineeringAgent)
    assert isinstance(app.state.conversation_store, PostgresConversationStore)
    assert app.state.conversation_repository is app.state.conversation_store
    assert app.state.database_engine is engine
    assert app.state.rate_limiter is not None
    assert app.state.agent._model_client.rate_limiter is app.state.rate_limiter
    assert app.state.agent._feedback_recorder is app.state.conversation_store
    assert app.state.agent._analytics_recorder is app.state.conversation_store
    assert app.state.analytics_repository is app.state.conversation_store
    assert app.state.analytics_admin_emails == set()
    assert app.state.knowledge_indexer is not None
    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
    assert engine.disposed


def test_database_backed_factory_normalizes_analytics_admin_emails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime, "GeminiClient", FakeModelClient)
    monkeypatch.setattr(runtime, "create_database_engine", lambda config: FakeEngine())
    monkeypatch.setattr(
        runtime,
        "create_session_factory",
        lambda configured_engine: object(),
    )

    app = runtime.create_database_backed_app(
        environment={
            **ENVIRONMENT,
            "ANALYTICS_ADMIN_EMAILS": " AnshDarji96@gmail.com, other@example.com ",
        }
    )

    assert app.state.analytics_admin_emails == {
        "anshdarji96@gmail.com",
        "other@example.com",
    }


def test_database_backed_factory_configures_and_closes_redis_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = FakeRetrievalCache()
    monkeypatch.setattr(
        runtime.RedisEvidenceCache,
        "from_url",
        lambda url: cache,
    )
    monkeypatch.setattr(runtime, "GeminiClient", FakeModelClient)
    monkeypatch.setattr(runtime, "create_database_engine", lambda config: FakeEngine())
    monkeypatch.setattr(
        runtime,
        "create_session_factory",
        lambda configured_engine: object(),
    )

    app = runtime.create_database_backed_app(
        environment={**ENVIRONMENT, "REDIS_URL": "redis://cache.internal"}
    )

    assert app.state.retrieval_cache is cache
    with TestClient(app):
        pass
    assert cache.closed


def test_database_backed_factory_rejects_missing_kb_version_before_opening_db(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runtime,
        "create_database_engine",
        lambda config: pytest.fail("database engine must not be created"),
    )
    environment = {
        **ENVIRONMENT,
        "ALUMNX_KB_DOCUMENT_VERSION": "",
    }

    with pytest.raises(RuntimeError, match="ALUMNX_KB_DOCUMENT_VERSION"):
        runtime.create_database_backed_app(environment=environment)


def test_database_backed_factory_requires_oidc_before_opening_db(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runtime,
        "create_database_engine",
        lambda config: pytest.fail("database engine must not be created"),
    )
    environment = {
        **ENVIRONMENT,
        "OIDC_ISSUER": "",
        "OIDC_AUDIENCE": "",
        "OIDC_JWKS_URL": "",
    }

    with pytest.raises(RuntimeError, match="OIDC_ISSUER"):
        runtime.create_database_backed_app(environment=environment)


def test_database_backed_factory_requires_google_client_secret_before_opening_db(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runtime,
        "create_database_engine",
        lambda config: pytest.fail("database engine must not be created"),
    )
    environment = {
        **ENVIRONMENT,
        "GOOGLE_OIDC_CLIENT_SECRET": "",
    }

    with pytest.raises(RuntimeError, match="GOOGLE_OIDC_CLIENT_SECRET"):
        runtime.create_database_backed_app(environment=environment)


def test_database_backed_factory_requires_rate_limit_hmac_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runtime,
        "create_database_engine",
        lambda config: pytest.fail("database engine must not be created"),
    )
    environment = {
        **ENVIRONMENT,
        "RATE_LIMIT_HMAC_KEY": "",
    }

    with pytest.raises(RuntimeError, match="RATE_LIMIT_HMAC_KEY"):
        runtime.create_database_backed_app(environment=environment)
