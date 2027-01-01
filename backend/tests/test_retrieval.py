import asyncio
import json
import logging
from types import SimpleNamespace

import pytest
from redis.exceptions import RedisError

from alumnx_agent.agents.context_engineering import Evidence
from alumnx_agent.knowledge.retrieval import PostgresKnowledgeRetriever
from alumnx_agent.knowledge.retrieval_cache import (
    RedisEvidenceCache,
    RetrievalCacheDataError,
)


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


class FakeEvidenceCache:
    def __init__(self, evidence: list[Evidence] | None = None) -> None:
        self.evidence = evidence
        self.read_keys: list[str] = []
        self.writes: list[tuple[str, list[Evidence], int]] = []

    async def get(self, key: str) -> list[Evidence] | None:
        self.read_keys.append(key)
        return self.evidence

    async def set(
        self,
        key: str,
        evidence: list[Evidence],
        *,
        ttl_seconds: int,
    ) -> None:
        self.writes.append((key, evidence, ttl_seconds))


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


def test_retriever_cache_hit_skips_embedding_and_database(
    caplog: pytest.LogCaptureFixture,
) -> None:
    evidence = [Evidence(source_id="kb:a", text="Cached public evidence")]
    cache = FakeEvidenceCache(evidence)
    embedding_client = FakeEmbeddingClient()
    session = FakeSession([])
    retriever = PostgresKnowledgeRetriever(
        session_factory=lambda: session,
        embedding_client=embedding_client,
        document_id="alumnx-overview",
        document_version="2026-12-30",
        cache=cache,
    )

    with caplog.at_level(logging.INFO, logger="alumnx_agent.events"):
        result = asyncio.run(retriever.retrieve("private question", limit=3))

    assert result == evidence
    assert embedding_client.inputs == []
    assert session.statements == []
    assert "private question" not in cache.read_keys[0]
    retrieval_events = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "alumnx_agent.events"
        and '"stage":"knowledge_retrieval"' in record.message
    ]
    assert retrieval_events[-1]["cache_hit"] is True


def test_retriever_cache_miss_writes_versioned_digest_with_ttl() -> None:
    cache = FakeEvidenceCache()
    retriever = PostgresKnowledgeRetriever(
        session_factory=lambda: FakeSession(
            [[_chunk("kb:a", "Retrieved evidence")], []]
        ),
        embedding_client=FakeEmbeddingClient(),
        document_id="alumnx-overview",
        document_version="2026-12-30",
        cache=cache,
    )

    evidence = asyncio.run(retriever.retrieve("private question", limit=3))

    assert evidence == [Evidence(source_id="kb:a", text="Retrieved evidence")]
    assert len(cache.writes) == 1
    key, cached_evidence, ttl_seconds = cache.writes[0]
    assert "private question" not in key
    assert cached_evidence == evidence
    assert ttl_seconds == 900


def test_retriever_falls_back_to_postgres_when_cache_is_unavailable() -> None:
    class UnavailableCache:
        async def get(self, key: str) -> None:
            raise RedisError("cache unavailable")

        async def set(
            self,
            key: str,
            evidence: list[Evidence],
            *,
            ttl_seconds: int,
        ) -> None:
            raise RedisError("cache unavailable")

    retriever = PostgresKnowledgeRetriever(
        session_factory=lambda: FakeSession(
            [[_chunk("kb:a", "Retrieved evidence")], []]
        ),
        embedding_client=FakeEmbeddingClient(),
        document_id="alumnx-overview",
        document_version="2026-12-30",
        cache=UnavailableCache(),
    )

    assert asyncio.run(retriever.retrieve("question", limit=3)) == [
        Evidence(source_id="kb:a", text="Retrieved evidence")
    ]


def test_redis_evidence_cache_rejects_malformed_cache_values() -> None:
    class FakeRedis:
        async def get(self, key: str) -> str:
            return '{"not":"a list"}'

        async def set(
            self,
            key: str,
            value: str,
            *,
            ex: int,
        ) -> object:
            return True

        async def aclose(self) -> None:
            return None

    cache = RedisEvidenceCache(FakeRedis())

    with pytest.raises(RetrievalCacheDataError, match="must be a list"):
        asyncio.run(cache.get("cache-key"))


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
