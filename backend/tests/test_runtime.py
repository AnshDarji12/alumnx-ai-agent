import pytest
from fastapi.testclient import TestClient

from alumnx_agent import runtime
from alumnx_agent.context_engineering import ContextEngineeringAgent
from alumnx_agent.conversation_store import PostgresConversationStore


DATABASE_URL = "postgresql://test:test@alumnx-dev.railway.app:5432/alumnx"
ENVIRONMENT = {
    "DATABASE_URL": DATABASE_URL,
    "GEMINI_FDE_TALENT_HUNT_KEY": "test-key",
    "ALUMNX_KB_DOCUMENT_VERSION": "test-version",
}


class FakeEngine:
    def __init__(self) -> None:
        self.disposed = False

    async def dispose(self) -> None:
        self.disposed = True


class FakeModelClient:
    def __init__(self, config: object) -> None:
        self.config = config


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
    assert app.state.knowledge_indexer is not None
    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
    assert engine.disposed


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
