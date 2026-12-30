import asyncio
from types import SimpleNamespace

import pytest

from alumnx_agent.retrieval import PostgresKnowledgeRetriever


class FakeEmbeddingClient:
    def __init__(self) -> None:
        self.inputs: list[list[str]] = []

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.inputs.append(texts)
        return [[0.01] * 768]


class FakeResult:
    def __init__(self, chunks: list[object]) -> None:
        self._chunks = chunks

    def scalars(self) -> "FakeResult":
        return self

    def all(self) -> list[object]:
        return self._chunks


class FakeSession:
    def __init__(self, results: list[list[object]]) -> None:
        self._results = iter(results)
        self.statements: list[object] = []

    async def __aenter__(self) -> "FakeSession":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    async def execute(self, statement: object) -> FakeResult:
        self.statements.append(statement)
        return FakeResult(next(self._results))


def _chunk(source_id: str, content: str) -> SimpleNamespace:
    return SimpleNamespace(source_id=source_id, content=content)


def test_retriever_fuses_vector_and_keyword_results_with_citations() -> None:
    session = FakeSession(
        [
            [
                _chunk("kb:a", "Vector and keyword match"),
                _chunk("kb:b", "Vector-only match"),
            ],
            [
                _chunk("kb:c", "Keyword-only match"),
                _chunk("kb:a", "Vector and keyword match"),
            ],
        ]
    )
    embedding_client = FakeEmbeddingClient()
    retriever = PostgresKnowledgeRetriever(
        session_factory=lambda: session,
        embedding_client=embedding_client,
        document_id="alumnx-overview",
        document_version="2026-12-30",
    )

    evidence = asyncio.run(retriever.retrieve("AI program details", limit=3))

    assert [item.source_id for item in evidence] == ["kb:a", "kb:c", "kb:b"]
    assert [item.text for item in evidence] == [
        "Vector and keyword match",
        "Keyword-only match",
        "Vector-only match",
    ]
    assert embedding_client.inputs == [["AI program details"]]
    assert len(session.statements) == 2
    for statement in session.statements:
        sql = str(statement)
        assert "knowledge_chunks.document_id" in sql
        assert "knowledge_chunks.document_version" in sql


def test_retriever_returns_empty_when_both_searches_find_nothing() -> None:
    session = FakeSession([[], []])
    retriever = PostgresKnowledgeRetriever(
        session_factory=lambda: session,
        embedding_client=FakeEmbeddingClient(),
        document_id="alumnx-overview",
        document_version="2026-12-30",
    )

    assert asyncio.run(retriever.retrieve("unknown fact", limit=5)) == []


@pytest.mark.parametrize(
    ("query", "limit"),
    [("", 5), (" \n ", 5), ("question", 0), ("question", -1)],
)
def test_retriever_rejects_empty_queries_and_nonpositive_limits(
    query: str,
    limit: int,
) -> None:
    embedding_client = FakeEmbeddingClient()
    session = FakeSession([[], []])
    retriever = PostgresKnowledgeRetriever(
        session_factory=lambda: session,
        embedding_client=embedding_client,
        document_id="alumnx-overview",
        document_version="2026-12-30",
    )

    with pytest.raises(ValueError):
        asyncio.run(retriever.retrieve(query, limit=limit))

    assert embedding_client.inputs == []
    assert session.statements == []


def test_retriever_rejects_embedding_dimension_mismatch_before_search() -> None:
    class WrongDimensionEmbedder:
        async def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[0.0] * 2]

    session = FakeSession([[], []])
    retriever = PostgresKnowledgeRetriever(
        session_factory=lambda: session,
        embedding_client=WrongDimensionEmbedder(),
        document_id="alumnx-overview",
        document_version="2026-12-30",
    )

    with pytest.raises(RuntimeError, match="768 dimensions"):
        asyncio.run(retriever.retrieve("question", limit=3))

    assert session.statements == []
