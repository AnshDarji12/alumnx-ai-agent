import asyncio
from collections.abc import Sequence
from dataclasses import replace

import pytest

from alumnx_agent.knowledge.ingestion import IngestedChunk
from alumnx_agent.knowledge.indexer import KnowledgeBaseIndexer


class FakeEmbeddingClient:
    def __init__(self, *, fail_on_call: int | None = None) -> None:
        self.calls: list[list[str]] = []
        self.fail_on_call = fail_on_call

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if len(self.calls) == self.fail_on_call:
            raise RuntimeError("embedding failed")
        return [[0.1] * 768 for _ in texts]


class FakeSession:
    def __init__(self) -> None:
        self.statements: list[object] = []
        self.commit_count = 0

    async def __aenter__(self) -> "FakeSession":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    async def execute(self, statement: object) -> None:
        self.statements.append(statement)

    async def commit(self) -> None:
        self.commit_count += 1


def _chunks(count: int) -> list[IngestedChunk]:
    return [
        IngestedChunk(
            document_id="alumnx-overview",
            document_version="2026-12-30",
            source_id=f"alumnx-overview:section:{index:04d}",
            section_id="section",
            title="Alumnx AI Labs Overview",
            section="Programs",
            chunk_index=index,
            content=f"Knowledge base chunk {index}.",
        )
        for index in range(1, count + 1)
    ]


def test_indexer_embeds_bounded_batches_and_upserts_versioned_chunks() -> None:
    session = FakeSession()
    embedder = FakeEmbeddingClient()
    indexer = KnowledgeBaseIndexer(
        session_factory=lambda: session,
        embedding_client=embedder,
    )
    chunks = _chunks(51)

    indexed = asyncio.run(indexer.index(chunks))

    assert indexed == 51
    assert [len(batch) for batch in embedder.calls] == [50, 1]
    assert len(session.statements) == 2
    delete_sql, upsert_sql = (str(statement) for statement in session.statements)
    assert "DELETE FROM knowledge_chunks" in delete_sql
    assert "INSERT INTO knowledge_chunks" in upsert_sql
    assert "ON CONFLICT" in upsert_sql
    assert session.commit_count == 1


def test_indexer_does_not_change_database_if_embedding_fails() -> None:
    session = FakeSession()
    indexer = KnowledgeBaseIndexer(
        session_factory=lambda: session,
        embedding_client=FakeEmbeddingClient(fail_on_call=2),
    )

    with pytest.raises(RuntimeError, match="embedding failed"):
        asyncio.run(indexer.index(_chunks(51)))

    assert session.statements == []
    assert session.commit_count == 0


def test_indexer_rejects_empty_or_mixed_document_versions() -> None:
    session = FakeSession()
    embedder = FakeEmbeddingClient()
    indexer = KnowledgeBaseIndexer(
        session_factory=lambda: session,
        embedding_client=embedder,
    )

    with pytest.raises(ValueError, match="at least one chunk"):
        asyncio.run(indexer.index([]))

    mixed = _chunks(2)
    mixed[1] = replace(mixed[1], document_version="new-version")
    with pytest.raises(ValueError, match="same document and version"):
        asyncio.run(indexer.index(mixed))

    assert embedder.calls == []
    assert session.statements == []


def test_indexer_rejects_duplicate_chunk_sources() -> None:
    session = FakeSession()
    indexer = KnowledgeBaseIndexer(
        session_factory=lambda: session,
        embedding_client=FakeEmbeddingClient(),
    )
    chunks = _chunks(2)
    chunks[1] = replace(chunks[1], source_id=chunks[0].source_id)

    with pytest.raises(ValueError, match="source IDs must be unique"):
        asyncio.run(indexer.index(chunks))

    assert session.statements == []


def test_indexer_rejects_wrong_embedding_dimensions() -> None:
    class WrongDimensionEmbedder:
        async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
            return [[0.1] * 2 for _ in texts]

    session = FakeSession()
    indexer = KnowledgeBaseIndexer(
        session_factory=lambda: session,
        embedding_client=WrongDimensionEmbedder(),
    )

    with pytest.raises(RuntimeError, match="768 dimensions"):
        asyncio.run(indexer.index(_chunks(1)))

    assert session.statements == []
    assert session.commit_count == 0
