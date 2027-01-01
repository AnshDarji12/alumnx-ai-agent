import pytest

from alumnx_agent.persistence import database
from alumnx_agent.persistence.db_models import EMBEDDING_DIMENSIONS, KnowledgeChunk


HOSTED_DATABASE_URL = (
    "postgresql://agent:private-password@alumnx-dev.railway.app:5432/alumnx"
)


def test_database_config_requires_a_hosted_database_url() -> None:
    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        database.DatabaseConfig.from_environment({})


@pytest.mark.parametrize(
    "url",
    [
        "sqlite:///./alumnx.db",
        "postgresql://agent:password@localhost:5432/alumnx",
        "postgresql://agent:password@127.0.0.1:5432/alumnx",
        "postgresql://agent:password@[::1]:5432/alumnx",
    ],
)
def test_database_config_rejects_local_or_non_postgres_storage(url: str) -> None:
    with pytest.raises(ValueError, match="hosted PostgreSQL"):
        database.DatabaseConfig.from_environment({"DATABASE_URL": url})


def test_database_config_normalizes_railway_url_without_exposing_password() -> None:
    config = database.DatabaseConfig.from_environment(
        {"DATABASE_URL": HOSTED_DATABASE_URL}
    )

    assert config.async_url == HOSTED_DATABASE_URL.replace(
        "postgresql://",
        "postgresql+psycopg://",
    )
    assert "private-password" not in repr(config)


def test_engine_factory_uses_remote_url_and_pre_ping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    expected_engine = object()

    def fake_create_async_engine(url: str, **kwargs: object) -> object:
        captured["url"] = url
        captured.update(kwargs)
        return expected_engine

    monkeypatch.setattr(database, "create_async_engine", fake_create_async_engine)
    config = database.DatabaseConfig.from_environment(
        {"DATABASE_URL": HOSTED_DATABASE_URL}
    )

    engine = database.create_database_engine(config)

    assert engine is expected_engine
    assert captured == {
        "url": config.async_url,
        "pool_pre_ping": True,
    }
    session_factory = database.create_session_factory(engine)
    assert session_factory.kw["bind"] is engine
    assert session_factory.kw["expire_on_commit"] is False


def test_database_engine_has_no_default_local_fallback() -> None:
    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        config = database.DatabaseConfig.from_environment({})
        database.create_database_engine(config)


def test_knowledge_chunk_schema_keeps_document_versions_and_vectors() -> None:
    table = KnowledgeChunk.__table__

    assert table.c.embedding.type.dim == EMBEDDING_DIMENSIONS == 768
    assert {
        "document_id",
        "document_version",
        "source_id",
        "title",
        "section",
        "content",
        "embedding",
        "metadata",
    }.issubset(table.c.keys())
    assert any(
        constraint.name == "uq_knowledge_chunks_document_version_source"
        for constraint in table.constraints
    )
    assert "ix_knowledge_chunks_embedding_hnsw" in {
        index.name for index in table.indexes
    }
    assert "ix_knowledge_chunks_content_fts" in {
        index.name for index in table.indexes
    }
